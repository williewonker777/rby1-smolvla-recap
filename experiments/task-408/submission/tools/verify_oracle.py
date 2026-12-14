"""Verify raw collection receipts before constructing the training view."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("data_root", type=Path)
p.add_argument("task")
p.add_argument("--spec", choices=["raw", "mixed"], default="raw")
args = p.parse_args()

ledger = json.loads((Path(__file__).resolve().parents[1] / "oracle-seeds.json").read_text())
block = ledger[args.task]
expected = block["seeds"]
if len(expected) != 50 or len(set(expected)) != 50 or any(not 0 <= s <= 9999 for s in expected):
    p.error(f"Invalid released seed list: {args.task}")
if sorted(block["seeds_in_view_order"]) != expected:
    p.error(f"Invalid released seed order: {args.task}")
if args.spec == "mixed":
    print(",".join(map(str, block["mixed_episode_indices"])))
else:
    raw = args.data_root / args.task / "oracle_raw"
    attempts = [json.loads(line) for line in (raw / "oracle_attempts.jsonl").read_text().splitlines()]
    if any(row["task"] != args.task or row["seed"] != i for i, row in enumerate(attempts)):
        p.error(f"Nonconsecutive or foreign collection attempts: {raw}")
    saved = [row for row in attempts if row["saved"]]
    seeds = [row["seed"] for row in saved]
    paths = [raw / row["raw"] / "episode.json" for row in saved]
    if seeds != expected or len(set(paths)) != 50 or set(paths) != set(raw.glob("episode-*/episode.json")):
        p.error(f"{args.task}: expected saved seeds {expected}; got {seeds}. Do not train this split.")
    print(",".join(str(seeds.index(seed)) for seed in block["seeds_in_view_order"]))
