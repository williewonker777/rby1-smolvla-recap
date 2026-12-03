"""Round12-iter TRAIN corpus: the Round11-iter corpus + T3 data of the T3 VLM specialist + T9 data of B0.

TASK-390 2026-12-01 (Claude, delegated; pi*0.6 Algorithm 1: T3 next iteration k=2, T9 first on-policy iteration k=1; cap
raised again under the user's earlier "상한 올려도 돼"). Rules (fixed before any Round12 rollout existed):
- The Round11-iter corpus (sha pinned) is kept with its indices, except `calibration`: on T3 and T9 the calibrators become
  the new Round12 rollouts (the latest behavior policy of each task); the earlier calibrators of T3/T9 become
  calibration=False. Every other task (T7/T10: the Round11 rollouts; the rest: R5 4040-4044) keeps its calibrators.
- New autonomous rows: complete rollouts round-12-iter/autonomous/r0/train/<task>/seed-<s> (scenes 4000-4039) of the
  pinned behavior policy (T3: round-07-vlm T3 specialist, T9: B0), family "<task>:<seed>", round "round12", repeat and
  noise seed kept (stock build_recap_mixed.rollout_records checks).
- Also aggregated (paper: all data collected so far; as Round08 aggregated the Round07 T10 rollouts of its behavior
  policy): the 20 complete T3 rollouts of the same T3 specialist from the Round07-vlm in-distribution check
  (round-07-vlm/autonomous/r0-r1/train/T3, scenes 4040-4049), round "round12", calibrators like the new rollouts, same
  checks. They have no corrections.
- New correction rows: round-12-iter/repairs/r0/train/<task>/seed-<s>, the Round06 correction checks.
- Cap: T3 at most 280, T9 at most 160, T7 260, T10 400, every other task 100; total = the sum of the caps.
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

PRIOR = E / "round-11-iter/corpus.json"
PRIOR_SHA = "6f67b2818f8a042c87d5f01118f9fd840d856e915aa80cd6919b7dd44e2c491b"
POLICY = {"T3": "1d4e417532fcb9b16fc3a8235066628a9e5a9eda4f0882362ce72594e8833ce6",
          "T9": "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"}
REPEAT = {"T3": 0, "T9": 0}
SEEDS = tuple(range(4000, 4040))
EXTRA = [(E / "round-07-vlm/autonomous", "T3", seed, r) for r in (0, 1) for seed in range(4040, 4050)]
CAP = dict({t: 100 for t in r6.TASKS}, **{"T3": 280, "T7": 260, "T9": 160, "T10": 400})
CAP_TOTAL = sum(CAP.values())


def autonomous_row(root, task, seed, repeat, horizon, tag):
    [row] = r6.rollout_records(root, task, seed, horizon)
    m = r6.read(root / "manifest.json")
    r6.need(row["policy_sha256"] == POLICY[task] and row["n_action_steps"] == 50
            and m["repeat"] == repeat and m["noise_seed"] == 70_000_000 + 100 * seed + repeat,
            f"not a Round12 behavior-policy rollout {task}/{seed}/r{repeat}")
    row.pop("terminal_source")
    row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0, family=f"{task}:{seed}",
               actor_start=0, calibration=True, terminal_path=str(root / "terminal_observation.npz"),
               video_sha256=r6.video_hashes(root / "dataset"), repeat=repeat, noise_seed=m["noise_seed"],
               round="round12", source_episode_id=m["episode_id"], collected_by=tag)
    return row


def build(out):
    r6.need(not out.exists(), "refuse to overwrite an existing corpus")
    r6.need(r6.sha(PRIOR) == PRIOR_SHA, "Round11-iter corpus changed")
    prior = r6.read(PRIOR)
    horizons = r6.read(E / "fixtures/eval_horizons.json")
    episodes = []
    for i, e in enumerate(prior["episodes"]):
        r6.need(e["episode_index"] == i, "Round11 indices not canonical")
        episodes.append(dict(e, calibration=bool(e["calibration"] and e["task"] not in POLICY)))
    new, extra, children, excluded, missing = [], [], [], [], []
    for task, repeat in REPEAT.items():
        for seed in SEEDS:
            root = HERE / "autonomous" / f"r{repeat}" / "train" / task / f"seed-{seed}"
            if not (root / "manifest.json").is_file():
                missing.append(dict(task=task, seed=seed, repeat=repeat))
                continue
            p = autonomous_row(root, task, seed, repeat, horizons[task], "round-12-iter")
            new.append(p)
            child = HERE / "repairs" / f"r{repeat}" / "train" / task / f"seed-{seed}"
            if (child / "manifest.json").is_file():
                c = r6.correction_row(child, root, p)
                if c is None:
                    excluded.append(dict(reason="no teacher takeover", task=task, seed=seed, repeat=repeat, child=str(child)))
                else:
                    children.append(dict(c, round="round12"))
    for base, task, seed, repeat in EXTRA:
        root = base / f"r{repeat}" / "train" / task / f"seed-{seed}"
        r6.need((root / "manifest.json").is_file(), f"missing Round07-vlm rollout {task}/{seed}/r{repeat}")
        extra.append(autonomous_row(root, task, seed, repeat, horizons[task], "round-07-vlm"))
    for r in new + extra + children:
        episodes.append(dict(r, episode_index=len(episodes)))
    per_task = Counter(e["task"] for e in episodes)
    r6.need(all(per_task[t] <= CAP[t] for t in r6.TASKS) and len(episodes) <= CAP_TOTAL, f"cap violated {dict(per_task)}")
    for task in POLICY:
        cal = [e for e in episodes if e["task"] == task and e["calibration"]]
        r6.need(cal and all(e.get("round") == "round12" and e["source"] == "autonomous" for e in cal), f"{task}: calibrators must be the new rollouts")
    r6.validate_physical(dict(episodes=[e for e in episodes if e.get("round") == "round12"]))
    summary = dict(total=len(episodes), per_task=dict(sorted(per_task.items(), key=lambda x: int(x[0][1:]))),
                   new_rollouts={t: sum(e["task"] == t for e in new) for t in POLICY},
                   new_rollout_successes={t: sum(e["success"] for e in new if e["task"] == t) for t in POLICY},
                   aggregated_round07vlm_T3=dict(rollouts=len(extra), successes=sum(e["success"] for e in extra)),
                   new_corrections=len(children), new_verified_corrections=sum(e["correction_verified"] for e in children),
                   excluded_no_takeover=len(excluded), missing_rollouts=len(missing))
    doc = dict(kind="round12-iter-train-corpus-v1", episodes=episodes, prior_corpus=str(PRIOR), prior_corpus_sha256=PRIOR_SHA,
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
