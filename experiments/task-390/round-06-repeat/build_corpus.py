"""Round06 TRAIN corpus: C978 + repeated B0 rollouts on T3/T7/T10 scenes + their scripted corrections.

TASK-390 2026-11-29 (Claude; the user raised the per-task cap for this round).
Rules (fixed before any Round06 outcome was read):
- C978 (round-04-training/corpus.json, sha pinned) is kept unchanged with its indices 0..977, except
  `calibration`: for T3, T7 and T10 the calibrators become the new B0 rollouts (the latest behavior
  policy for those tasks); the R5 rollouts there become calibration=False. The other tasks keep R5.
- New autonomous rows: every complete rollout autonomous/r<k>/train/<task>/seed-<s> (stock
  build_recap_mixed.rollout_records checks), family "<task>:<s>" (all repeats of a scene and their
  corrections share a family, so the critic's out-of-fold split never sees a scene on both sides),
  behavior policy B0, repeat and noise seed kept.
- New correction rows: repairs/r<k>/train/<task>/seed-<s>. The parent is the rollout with the same task,
  scene and repeat and must be a failed horizon rollout. Checks as round2_corpus.child_record: parent
  hashes, bit-exact prefix actions and targets, replay state error <= 0.05, controller ownership,
  official stop rule. A takeover that succeeds is a verified correction (actor and critic); a takeover
  that fails is critic-only; no takeover is excluded and listed.
- Cap: T3, T7, T10 at most 180 episodes each; every other task at most 100; at most 1,240 in total (the sum of
  the per-task caps). 2026-11-30 06:12 correction: the first total, 1,158, was C978 + 180 rollouts and left out
  the corrections that the per-task caps (100 + 60 + 20) already included.
Usage: build_corpus.py [--out corpus.json]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
sys.path[:0] = [str(E / "next-round/code"), str(E / "code/train-lib"), str(P / "vla_lab/scripts"), str(P / "scripts")]
from build_recap_mixed import numeric_hash, read_dataset, rollout_records  # noqa: E402
from iter_recap_corpus import video_hashes  # noqa: E402
from round2_corpus import validate_physical  # noqa: E402

PRIOR = E / "round-04-training/corpus.json"
PRIOR_SHA = "457e056ab6526afa4c7ae8a1aa787c3da5890636191931b3fcf463104d4ed54b"
B0_POLICY_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"
TARGET = ("T3", "T7", "T10")
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4040, 4050))
REPEATS = tuple(range(6))
CAP = dict({t: 100 for t in TASKS}, **{t: 180 for t in TARGET})
CAP_TOTAL = sum(CAP.values())  # 1,240


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def autonomous_row(root, task, seed, repeat, horizon):
    [row] = rollout_records(root, task, seed, horizon)
    m = read(root / "manifest.json")
    need(row["policy_sha256"] == B0_POLICY_SHA and row["n_action_steps"] == 50
         and m["repeat"] == repeat and m["noise_seed"] == 70_000_000 + 100 * seed + repeat,
         f"not a Round06 B0 repeat {task}/{seed}/r{repeat}")
    row.pop("terminal_source")
    row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0, family=f"{task}:{seed}",
               actor_start=0, calibration=True, terminal_path=str(root / "terminal_observation.npz"),
               video_sha256=video_hashes(root / "dataset"), repeat=repeat, noise_seed=m["noise_seed"],
               round="round06", source_episode_id=m["episode_id"])
    return row


def correction_row(root, parent_root, p):
    m = read(root / "manifest.json")
    task, seed = p["task"], p["seed"]
    need(m["task"] == task and m["seed"] == seed and m["split"] == "train" and m["action_source"] == "scripted_recovery"
         and m["repeat"] == p["repeat"] and m["noise_seed"] == p["noise_seed"], "child source mismatch")
    need(Path(m["parent"]).resolve() == parent_root.resolve() and sha(parent_root / "manifest.json") == m["parent_manifest_sha256"]
         and sha(parent_root / "execution.npz") == m["parent_execution_sha256"], "parent hash mismatch")
    need(not p["success"], "corrections need a failed parent")
    cut = m.get("prefix_actions")
    if cut is None:
        need(m["success_original"] is False and m["correction_verified"] is False, "invalid no-takeover outcome")
        return None
    [row] = read_dataset(root / "dataset")
    n, h, success = m["executed_actions"], p["horizon"], m["success_original"]
    need(type(success) is bool and type(cut) is int and 0 < cut < n <= h, "invalid executed suffix")
    need(m.get("no_reset_after_takeover") is True and m.get("failure_proof") and m.get("fps") == 15 and m.get("horizon") == h
         and m.get("terminal_observation_index") == n and m.get("success_label_source") == "success_original"
         and m["correction_verified"] is success, "child intervention/terminal evidence missing")
    need((success and n < h and m["official_steps"] == n + 1) or (not success and n == h and m["official_steps"] == n),
         "false termination")
    need(row["row_count"] == n and row["instruction"] == p["instruction"], "child dataset mismatch")
    with np.load(root / "execution.npz") as z, np.load(parent_root / "execution.npz") as q:
        need(numeric_hash(z["states"], z["actions"]) == row["numeric_sha256"], "execution numeric mismatch")
        need(np.array_equal(z["actions"][:cut], q["actions"][:cut])
             and np.array_equal(z["simulator_targets"][:cut], q["simulator_targets"][:cut]), "altered parent prefix")
        need(np.max(np.abs(z["states"][:cut + 1] - q["states"][:cut + 1])) <= .05, "replay divergence")
        need(np.array_equal(z["controller"], np.r_[np.zeros(cut), np.ones(n - cut)]), "controller ownership mismatch")
    r = {k: v for k, v in row.items() if k not in ("states", "actions")}
    r.update(task=task, seed=seed, horizon=h, family=p["family"], source="scripted_recovery", success=success,
             actor_start=cut, calibration=False, correction_verified=success, dataset_root=str(root / "dataset"),
             physical_episode_index=0, preterminal_actions=n, terminal_path=str(root / "terminal_observation.npz"),
             terminal_sha256=sha(root / "terminal_observation.npz"), source_episode_id="branch:" + sha(root / "manifest.json"),
             source_manifest_sha256=sha(root / "manifest.json"), branch_manifest_sha256=sha(root / "manifest.json"),
             parent_manifest_sha256=m["parent_manifest_sha256"], parent_execution_sha256=m["parent_execution_sha256"],
             video_sha256=video_hashes(root / "dataset"), repeat=p["repeat"], noise_seed=p["noise_seed"], round="round06",
             parent_dataset_root=p["dataset_root"])
    return r


def build(out):
    need(not out.exists(), "refuse to overwrite an existing corpus")
    need(sha(PRIOR) == PRIOR_SHA, "C978 changed")
    prior = read(PRIOR)
    horizons = read(E / "fixtures/eval_horizons.json")
    episodes = []
    for i, e in enumerate(prior["episodes"]):
        need(e["episode_index"] == i, "C978 indices not canonical")
        episodes.append(dict(e, calibration=bool(e["calibration"] and e["task"] not in TARGET)))
    new, children, excluded, missing = [], [], [], []
    for task in TARGET:
        for seed in SEEDS:
            for repeat in REPEATS:
                root = HERE / "autonomous" / f"r{repeat}" / "train" / task / f"seed-{seed}"
                if not (root / "manifest.json").is_file():
                    missing.append(dict(task=task, seed=seed, repeat=repeat))
                    continue
                p = autonomous_row(root, task, seed, repeat, horizons[task])
                new.append(p)
                child = HERE / "repairs" / f"r{repeat}" / "train" / task / f"seed-{seed}"
                if (child / "manifest.json").is_file():
                    c = correction_row(child, root, p)
                    if c is None:
                        excluded.append(dict(reason="no teacher takeover", task=task, seed=seed, repeat=repeat, child=str(child)))
                    else:
                        children.append(c)
    for r in new + children:
        episodes.append(dict(r, episode_index=len(episodes)))
    per_task = Counter(e["task"] for e in episodes)
    need(all(per_task[t] <= CAP[t] for t in TASKS) and len(episodes) <= CAP_TOTAL, f"cap violated {dict(per_task)}")
    for t in TASKS:
        cal = [e for e in episodes if e["task"] == t and e["calibration"]]
        if t in TARGET:
            need(cal and all(e.get("round") == "round06" and e["source"] == "autonomous" for e in cal), f"{t}: calibrators must be the new B0 rollouts")
        else:
            need(sorted(e["seed"] for e in cal) == list(range(4040, 4045)), f"{t}: calibrators must stay R5 4040-4044")
    validate_physical(dict(episodes=[e for e in episodes if e.get("round") == "round06"]))
    summary = dict(total=len(episodes), per_task=dict(sorted(per_task.items(), key=lambda x: int(x[0][1:]))),
                   sources=dict(Counter(e["source"] for e in episodes)), new_rollouts=len(new),
                   new_rollout_successes={t: sum(e["success"] for e in new if e["task"] == t) for t in TARGET},
                   new_corrections=len(children), new_verified_corrections=sum(e["correction_verified"] for e in children),
                   excluded_no_takeover=len(excluded), missing_rollouts=len(missing),
                   scenes_with_both_outcomes={t: sum(1 for s in SEEDS if len({e["success"] for e in new if e["task"] == t and e["seed"] == s}) == 2) for t in TARGET})
    doc = dict(kind="round06-repeat-train-corpus-v1", episodes=episodes, prior_corpus=str(PRIOR), prior_corpus_sha256=PRIOR_SHA,
               excluded=excluded, missing=missing, cap=dict(per_task=CAP, total=CAP_TOTAL, approved="user 2026-11-29 option (b)"),
               base_manifest_sha256=prior.get("base_manifest_sha256"), base_video_sha256=prior.get("base_video_sha256"),
               behavior_policy_sha256=B0_POLICY_SHA, target_tasks=list(TARGET), seeds=list(SEEDS), repeats=list(REPEATS),
               production_complete=not missing, diagnostic_only=False, summary=summary)
    with out.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "corpus.json")
    print(json.dumps(build(ap.parse_args().out), indent=2, sort_keys=True))
