"""Round08-T10 TRAIN corpus: the Round06 corpus + T10 iteration-2 data collected by the Round06-spec T10 specialist.

TASK-390 2026-12-01 (Claude, delegated; pi*0.6 Algorithm 1 iteration k=2 for T10; cap raised under the user's earlier
"상한 올려도 돼"). Rules (fixed before any Round08 label existed):
- The Round06 corpus (sha pinned) is kept with its indices 0..1191, except `calibration`: on T10 the calibrators
  become the new specialist rollouts (the latest behavior policy for T10, as Round06 did for B0); the Round06 B0
  repeats of T10 become calibration=False. Every other task keeps its Round06 calibrators.
- New autonomous rows: complete rollouts of the T10 specialist (policy identity pinned) from
  round-07-indist/autonomous/r{0,1}/train/T10/seed-{4040..4049} and round-08-t10/autonomous/r{0,1}/train/T10/seed-{4000..4039}
  (stock build_recap_mixed.rollout_records checks), family "T10:<seed>", round "round08", repeat and noise seed kept.
- New correction rows: round-08-t10/repairs/r<k>/train/T10/seed-<s> with the same checks as the Round06 corpus
  (bit-exact prefix, replay error <= 0.05, controller ownership, official stop rule). A takeover that succeeds is a
  verified correction; one that fails is critic-only; no takeover is excluded and listed.
- Cap: T10 at most 320 episodes; every other task unchanged (T3, T7 at most 180, others at most 100); total <= 1,380.
Usage: build_corpus.py [--out corpus.json]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(E / "round-06-repeat"))
import build_corpus as r6  # noqa: E402  (Round06 corpus builder: rollout_records, correction checks, validate_physical)

PRIOR = E / "round-06-repeat/corpus.json"
PRIOR_SHA = "07ae5b4190040f4c92e2da7d40ba391de3a64292a0a5e73b29d0cd84897b4dcc"
SPEC_POLICY_SHA = "c3b85d30a93849e330ad4cd5ccc946b0973b3902a73e732e52474e4f8e34ab1e"
TASK = "T10"
SOURCES = ((E / "round-07-indist/autonomous", tuple(range(4040, 4050))), (HERE / "autonomous", tuple(range(4000, 4040))))
REPEATS = (0, 1)
CAP = dict({t: 100 for t in r6.TASKS}, **{"T3": 180, "T7": 180, "T10": 320})
CAP_TOTAL = sum(CAP.values())  # 1,380


def autonomous_row(root, seed, repeat, horizon):
    [row] = r6.rollout_records(root, TASK, seed, horizon)
    m = r6.read(root / "manifest.json")
    r6.need(row["policy_sha256"] == SPEC_POLICY_SHA and row["n_action_steps"] == 50
            and m["repeat"] == repeat and m["noise_seed"] == 70_000_000 + 100 * seed + repeat,
            f"not a T10-specialist repeat {seed}/r{repeat}")
    row.pop("terminal_source")
    row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0, family=f"{TASK}:{seed}",
               actor_start=0, calibration=True, terminal_path=str(root / "terminal_observation.npz"),
               video_sha256=r6.video_hashes(root / "dataset"), repeat=repeat, noise_seed=m["noise_seed"],
               round="round08", source_episode_id=m["episode_id"])
    return row


def build(out):
    r6.need(not out.exists(), "refuse to overwrite an existing corpus")
    r6.need(r6.sha(PRIOR) == PRIOR_SHA, "Round06 corpus changed")
    prior = r6.read(PRIOR)
    horizons = r6.read(E / "fixtures/eval_horizons.json")
    episodes = []
    for i, e in enumerate(prior["episodes"]):
        r6.need(e["episode_index"] == i, "Round06 indices not canonical")
        episodes.append(dict(e, calibration=bool(e["calibration"] and e["task"] != TASK)))
    new, children, excluded, missing = [], [], [], []
    for base, seeds in SOURCES:
        for seed in seeds:
            for repeat in REPEATS:
                root = base / f"r{repeat}" / "train" / TASK / f"seed-{seed}"
                if not (root / "manifest.json").is_file():
                    missing.append(dict(seed=seed, repeat=repeat, root=str(root)))
                    continue
                p = autonomous_row(root, seed, repeat, horizons[TASK])
                new.append(p)
                child = HERE / "repairs" / f"r{repeat}" / "train" / TASK / f"seed-{seed}"
                if (child / "manifest.json").is_file():
                    c = r6.correction_row(child, root, p)
                    if c is None:
                        excluded.append(dict(reason="no teacher takeover", seed=seed, repeat=repeat, child=str(child)))
                    else:
                        children.append(dict(c, round="round08"))
    for r in new + children:
        episodes.append(dict(r, episode_index=len(episodes)))
    per_task = Counter(e["task"] for e in episodes)
    r6.need(all(per_task[t] <= CAP[t] for t in r6.TASKS) and len(episodes) <= CAP_TOTAL, f"cap violated {dict(per_task)}")
    cal = [e for e in episodes if e["task"] == TASK and e["calibration"]]
    r6.need(cal and all(e.get("round") == "round08" and e["source"] == "autonomous" for e in cal), "T10 calibrators must be the new rollouts")
    r6.validate_physical(dict(episodes=[e for e in episodes if e.get("round") == "round08"]))
    summary = dict(total=len(episodes), per_task=dict(sorted(per_task.items(), key=lambda x: int(x[0][1:]))),
                   new_rollouts=len(new), new_rollout_successes=sum(e["success"] for e in new),
                   new_corrections=len(children), new_verified_corrections=sum(e["correction_verified"] for e in children),
                   excluded_no_takeover=len(excluded), missing_rollouts=len(missing))
    doc = dict(kind="round08-t10-train-corpus-v1", episodes=episodes, prior_corpus=str(PRIOR), prior_corpus_sha256=PRIOR_SHA,
               excluded=excluded, missing=missing, cap=dict(per_task=CAP, total=CAP_TOTAL, approved="user 2026-11-29 '상한 올려도 돼'"),
               base_manifest_sha256=prior.get("base_manifest_sha256"), base_video_sha256=prior.get("base_video_sha256"),
               behavior_policy_sha256=SPEC_POLICY_SHA, target_tasks=[TASK], production_complete=not missing,
               diagnostic_only=False, summary=summary)
    with out.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "corpus.json")
    print(json.dumps(build(ap.parse_args().out), indent=2, sort_keys=True))
