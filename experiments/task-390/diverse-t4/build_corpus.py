"""Diverse-T4 TRAIN corpus: the Round13b-T4 corpus + the speed-diverse B0 rollouts (TASK-390, Claude, 2026-12-03).

Rules (fixed before any production diverse rollout existed; layout of round-13b-t4/build_corpus.py):
- The Round13b-T4 corpus (sha pinned) is kept unchanged with its indices, calibrators included (on T4 the Round13b B0
  rollouts r0/r1, so the label threshold rule stays the Round13b one: 60th percentile of B0's own advantages, zero floor).
- New autonomous rows: complete rollouts diverse-t4/autonomous/r<k>/train/T4/seed-<s> (k = 10..15, scenes 4000-4039) of
  B0 executed through TimeWarp(SPEED[k]) (collect_diverse.py); family "T4:<seed>" (the scene's fold, as its Round13b
  rollouts), round "diverse", calibration false, behavior_speed SPEED[k].
- No new corrections (the Round13b v2 corrections stay, as part of the Round13b corpus).
- Cap: T4 at most 460 (Round13b 220 with 201 used, + 240 diverse); every other task unchanged.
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
import build_corpus as r6  # noqa: E402  (Round06 corpus builder: rollout_records, validate_physical)

PRIOR = E / "round-13b-t4/corpus.json"
PRIOR_SHA = "f303cf300557c23af6635043a1b601a151984a0b9e41e23f670dace41cb97461"
B0_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"
SPEED = {10: 0.5, 11: 0.63, 12: 0.8, 13: 1.25, 14: 1.6, 15: 2.0}
SEEDS = tuple(range(4000, 4040))
CAP = dict({t: 100 for t in r6.TASKS}, **{"T3": 280, "T4": 460, "T7": 260, "T9": 160, "T10": 400})
CAP_TOTAL = sum(CAP.values())


def diverse_row(root, seed, repeat, horizon):
    [row] = r6.rollout_records(root, "T4", seed, horizon)
    m = r6.read(root / "manifest.json")
    bp = m.get("behavior_perturbation") or {}
    r6.need(row["policy_sha256"] == B0_SHA and row["n_action_steps"] == 50 and m["repeat"] == repeat
            and m["noise_seed"] == 70_000_000 + 100 * seed + repeat and bp.get("kind") == "time_warp_v1"
            and bp.get("speed") == SPEED[repeat] and bp.get("control_steps") == m["executed_actions"],
            f"not a diverse-T4 B0 rollout {seed}/r{repeat}")
    row.pop("terminal_source")
    row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0, family=f"T4:{seed}",
               actor_start=0, calibration=False, terminal_path=str(root / "terminal_observation.npz"),
               video_sha256=r6.video_hashes(root / "dataset"), repeat=repeat, noise_seed=m["noise_seed"],
               round="diverse", source_episode_id=m["episode_id"], behavior_speed=SPEED[repeat])
    return row


def build(out):
    r6.need(not out.exists(), "refuse to overwrite an existing corpus")
    r6.need(r6.sha(PRIOR) == PRIOR_SHA, "Round13b-T4 corpus changed")
    prior = r6.read(PRIOR)
    horizons = r6.read(E / "fixtures/eval_horizons.json")
    episodes = []
    for i, e in enumerate(prior["episodes"]):
        r6.need(e["episode_index"] == i, "Round13b indices not canonical")
        episodes.append(dict(e))
    new, missing = [], []
    for repeat in SPEED:
        for seed in SEEDS:
            root = HERE / "autonomous" / f"r{repeat}" / "train" / "T4" / f"seed-{seed}"
            if not (root / "manifest.json").is_file():
                missing.append(dict(task="T4", seed=seed, repeat=repeat))
                continue
            new.append(diverse_row(root, seed, repeat, horizons["T4"]))
    for r in new:
        episodes.append(dict(r, episode_index=len(episodes)))
    per_task = Counter(e["task"] for e in episodes)
    r6.need(all(per_task[t] <= CAP[t] for t in r6.TASKS) and len(episodes) <= CAP_TOTAL, f"cap violated {dict(per_task)}")
    cal = [e for e in episodes if e["task"] == "T4" and e["calibration"]]
    r6.need(cal and all(e.get("round") == "round13b" and e["source"] == "autonomous" for e in cal), "T4 calibrators changed")
    r6.validate_physical(dict(episodes=[e for e in episodes if e.get("round") == "diverse"]))
    by_speed = {str(s): dict(rollouts=sum(e["behavior_speed"] == s for e in new),
                             successes=sum(e["success"] for e in new if e["behavior_speed"] == s),
                             median_length=sorted(e["preterminal_actions"] for e in new if e["behavior_speed"] == s and e["success"])[
                                 sum(e["success"] for e in new if e["behavior_speed"] == s) // 2]
                             if any(e["success"] for e in new if e["behavior_speed"] == s) else None)
                for s in SPEED.values()}
    summary = dict(total=len(episodes), per_task=dict(sorted(per_task.items(), key=lambda x: int(x[0][1:]))),
                   new_rollouts=len(new), new_rollout_successes=sum(e["success"] for e in new), by_speed=by_speed,
                   missing_rollouts=len(missing))
    doc = dict(kind="diverse-t4-train-corpus-v1", episodes=episodes, prior_corpus=str(PRIOR), prior_corpus_sha256=PRIOR_SHA,
               missing=missing, cap=dict(per_task=CAP, total=CAP_TOTAL, approved="user 2026-11-29 '상한 올려도 돼'; 2026-12-03 diverse-T4 request"),
               base_manifest_sha256=prior.get("base_manifest_sha256"), base_video_sha256=prior.get("base_video_sha256"),
               behavior_policy_sha256={"T4": B0_SHA}, behavior_perturbation="collect_diverse.TimeWarp, speeds by repeat " + json.dumps(SPEED),
               target_tasks=["T4"], production_complete=not missing, diagnostic_only=False, summary=summary)
    with out.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "corpus.json")
    print(json.dumps(build(ap.parse_args().out), indent=2, sort_keys=True))
