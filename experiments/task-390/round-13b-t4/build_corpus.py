"""Round13b-T4 TRAIN corpus: the Round12-iter corpus + T4 data of B0 with correction recipe v2 (t4-repair/).

TASK-390 2026-12-02 (Claude, delegated; pi*0.6 Algorithm 1, the first on-policy iteration for T4). Rules (fixed before any
Round13b rollout existed; the layout follows round-13-iter/build_corpus.py):
- The Round12-iter corpus (sha pinned) is kept with its indices, except `calibration`: on T4 the calibrators become the new
  Round13b B0 rollouts (the T4 behavior policy); every other task keeps its calibrators.
- New autonomous rows: complete rollouts round-13b-t4/autonomous/r<k>/train/T4/seed-<s> (k = 0, 1; scenes 4000-4039) of B0,
  family "T4:<seed>", round "round13b".
- New correction rows (the Round06 correction checks): round-13b-t4/repairs/r<k>/train/T4/seed-<s>, children of the new
  rollouts. A child without a teacher takeover is excluded, as before.
- Cap: T4 at most 220 (the Round12 cap was 100 with 97 used), every other task unchanged; total = the sum of the caps.
Usage: build_corpus.py [--out corpus.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(E / "round-06-repeat"))
import build_corpus as r6  # noqa: E402  (Round06 corpus builder: rollout_records, correction checks, validate_physical)

PRIOR = E / "round-12-iter/corpus.json"
PRIOR_SHA = "be6d24acff73c4a35ad037d5d255a9f831d4244a5ffae80bced354c9fe452459"
POLICY = {"T4": "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"}  # B0
REPEATS = {"T4": (0, 1)}
SEEDS = tuple(range(4000, 4040))
CAP = dict({t: 100 for t in r6.TASKS}, **{"T3": 280, "T4": 220, "T7": 260, "T9": 160, "T10": 400})
CAP_TOTAL = sum(CAP.values())


def autonomous_row(root, task, seed, repeat, horizon):
    [row] = r6.rollout_records(root, task, seed, horizon)
    m = r6.read(root / "manifest.json")
    r6.need(row["policy_sha256"] == POLICY[task] and row["n_action_steps"] == 50
            and m["repeat"] == repeat and m["noise_seed"] == 70_000_000 + 100 * seed + repeat,
            f"not a Round13b B0 rollout {task}/{seed}/r{repeat}")
    row.pop("terminal_source")
    row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0, family=f"{task}:{seed}",
               actor_start=0, calibration=True, terminal_path=str(root / "terminal_observation.npz"),
               video_sha256=r6.video_hashes(root / "dataset"), repeat=repeat, noise_seed=m["noise_seed"],
               round="round13b", source_episode_id=m["episode_id"])
    return row


def build(out):
    r6.need(not out.exists(), "refuse to overwrite an existing corpus")
    r6.need(r6.sha(PRIOR) == PRIOR_SHA, "Round12-iter corpus changed")
    prior = r6.read(PRIOR)
    r6.need(prior["cap"]["per_task"] == {t: CAP[t] for t in r6.TASKS if t != "T4"} | {"T4": 100}, "Round12 caps changed")
    horizons = r6.read(E / "fixtures/eval_horizons.json")
    episodes = []
    for i, e in enumerate(prior["episodes"]):
        r6.need(e["episode_index"] == i, "Round12 indices not canonical")
        episodes.append(dict(e, calibration=bool(e["calibration"] and e["task"] not in POLICY)))
    new, children, excluded, missing = [], [], [], []
    for task, repeats in REPEATS.items():
        for repeat in repeats:
            for seed in SEEDS:
                root = HERE / "autonomous" / f"r{repeat}" / "train" / task / f"seed-{seed}"
                if not (root / "manifest.json").is_file():
                    missing.append(dict(task=task, seed=seed, repeat=repeat))
                    continue
                p = autonomous_row(root, task, seed, repeat, horizons[task])
                new.append(p)
                child = HERE / "repairs" / f"r{repeat}" / "train" / task / f"seed-{seed}"
                if (child / "manifest.json").is_file():
                    c = r6.correction_row(child, root, p)
                    if c is None:
                        excluded.append(dict(reason="no teacher takeover", task=task, seed=seed, repeat=repeat, child=str(child)))
                    else:
                        children.append(dict(c, round="round13b", correction_batch="t4v2"))
    for r in new + children:
        episodes.append(dict(r, episode_index=len(episodes)))
    per_task = Counter(e["task"] for e in episodes)
    r6.need(all(per_task[t] <= CAP[t] for t in r6.TASKS) and len(episodes) <= CAP_TOTAL, f"cap violated {dict(per_task)}")
    for task in POLICY:
        cal = [e for e in episodes if e["task"] == task and e["calibration"]]
        r6.need(cal and all(e.get("round") == "round13b" and e["source"] == "autonomous" for e in cal), f"{task}: calibrators must be the new rollouts")
    r6.validate_physical(dict(episodes=[e for e in episodes if e.get("round") == "round13b"]))
    summary = dict(total=len(episodes), per_task=dict(sorted(per_task.items(), key=lambda x: int(x[0][1:]))),
                   new_rollouts={t: sum(e["task"] == t for e in new) for t in POLICY},
                   new_rollout_successes={t: sum(e["success"] for e in new if e["task"] == t) for t in POLICY},
                   new_corrections=dict(Counter(f'{e["task"]}:{e["correction_batch"]}' for e in children)),
                   new_verified_corrections=dict(Counter(f'{e["task"]}:{e["correction_batch"]}' for e in children if e["correction_verified"])),
                   excluded_no_takeover=len(excluded), missing_rollouts=len(missing))
    doc = dict(kind="round13b-t4-train-corpus-v1", episodes=episodes, prior_corpus=str(PRIOR), prior_corpus_sha256=PRIOR_SHA,
               excluded=excluded, missing=missing, cap=dict(per_task=CAP, total=CAP_TOTAL, approved="user 2026-11-29 '상한 올려도 돼'"),
               base_manifest_sha256=prior.get("base_manifest_sha256"), base_video_sha256=prior.get("base_video_sha256"),
               behavior_policy_sha256=POLICY, target_tasks=list(POLICY), production_complete=not missing,
               diagnostic_only=False, summary=summary)
    with out.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "corpus.json")
    print(json.dumps(build(ap.parse_args().out), indent=2, sort_keys=True))
