"""CPU diagnostic (TASK-390, Claude, 2026-12-02): at the takeover state of verified corrections, does the specialist's
positive condition point at the teacher's correction rather than at what its parent policy did there?

For each verified correction child of the task in CORPUS (source scripted_recovery, correction_verified, actor_start = cut):
the observation at frame cut of the child's dataset (identical to the parent's state there, replay-checked) is given to the
policy with "...\nAdvantage: positive", "...\nAdvantage: negative" and the plain prompt, K noise seeds each, and the
predicted 50-action chunks are compared with T = the teacher's actions cut..cut+49 and P = the parent's actions cut..cut+49
(mean |difference| / B0 action s.d., arm dims 0-13; gripper dims 14-15 reported separately).
  delta(c) = mean d(c, T) - mean d(c, P)   (negative = closer to the teacher)
  direction_correct = delta(positive) < delta(negative)
Also: the share of predicted chunks whose first 10 gripper commands open the hand when the teacher's first action opens it.
The corrections are training data of the specialists (in-distribution); not a success evaluation.
Usage: probe_takeover.py --policy DIR --b0 DIR --corpus C --task T --output JSON [--k 4] [--seed 1000] [--max 30]
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from probe_indicator import CAMERAS, action_std, load_policy, predict  # noqa: E402

CHUNK = 50


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--b0", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max", type=int, default=30)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    std = action_std(a.b0)
    es = [e for e in json.loads(a.corpus.read_text())["episodes"]
          if e["task"] == a.task and e["source"] == "scripted_recovery" and e.get("correction_verified") is True
          and e.get("success") is True]
    es = sorted(es, key=lambda e: e["episode_index"])[: a.max]
    policy = load_policy(a.policy)

    def dist(x, y):
        z = np.abs(x - y) / std
        return float(z[:, :14].mean()), float(z[:, 14:].mean())

    rows = []
    for e in es:
        root = Path(e["dataset_root"]).parent
        m = json.loads((root / "manifest.json").read_text())
        cut = int(e["actor_start"])
        parent = Path(m["parent"])
        with np.load(root / "execution.npz") as z:
            teacher = np.asarray(z["actions"][cut:cut + CHUNK], dtype=np.float64)
        with np.load(parent / "execution.npz") as z:
            par = np.asarray(z["actions"][cut:cut + CHUNK], dtype=np.float64)
        n = min(len(teacher), len(par))
        if n < CHUNK:
            continue
        ds = LeRobotDataset("local/probe", root=e["dataset_root"], video_backend="pyav")
        row = ds[e["row_start"] + cut]
        if int(row["frame_index"]) != cut:
            raise ValueError("frame index mismatch")
        obs = {"observation.state": row["observation.state"][None]}
        obs.update({k: row[k][None] for k in CAMERAS})
        text = e["instruction"]
        preds = {c: [predict(policy, obs, text + suffix, a.seed + k) for k in range(a.k)]
                 for c, suffix in (("positive", "\nAdvantage: positive"), ("negative", "\nAdvantage: negative"), ("plain", ""))}
        d = {c: dict(teacher=float(np.mean([dist(x, teacher)[0] for x in xs])), parent=float(np.mean([dist(x, par)[0] for x in xs])))
             for c, xs in preds.items()}
        delta = {c: v["teacher"] - v["parent"] for c, v in d.items()}
        side = 15 if a.task in ("T3", "T7", "T9") else None  # left gripper command for left-hand tasks
        opens = None
        if side is not None and teacher[0, side] > .5 >= par[0, side]:
            opens = {c: float(np.mean([float((x[:10, side] > .5).any()) for x in xs])) for c, xs in preds.items()}
        rows.append(dict(episode_index=e["episode_index"], seed=e["seed"], cut=cut, delta=delta, distances=d,
                         direction_correct=bool(delta["positive"] < delta["negative"]),
                         teacher_parent=dist(teacher, par)[0], teacher_opens_hand=opens))
        print("TAKEOVER", e["episode_index"], e["seed"], cut, json.dumps({c: round(v, 4) for c, v in delta.items()}),
              rows[-1]["direction_correct"], opens, flush=True)
    summary = dict(n=len(rows), direction_correct_share=float(np.mean([r["direction_correct"] for r in rows])) if rows else None,
                   mean_delta={c: float(np.mean([r["delta"][c] for r in rows])) for c in ("positive", "negative", "plain")} if rows else None,
                   closer_to_teacher_share={c: float(np.mean([r["delta"][c] < 0 for r in rows])) for c in ("positive", "negative", "plain")} if rows else None,
                   teacher_parent_distance=float(np.mean([r["teacher_parent"] for r in rows])) if rows else None,
                   hand_opens={c: float(np.mean([r["teacher_opens_hand"][c] for r in rows if r["teacher_opens_hand"]]))
                               for c in ("positive", "negative", "plain")} if any(r["teacher_opens_hand"] for r in rows) else None)
    doc = dict(kind="takeover-state-probe-v1", policy=str(a.policy), task=a.task, corpus=str(a.corpus), k=a.k, seed=a.seed,
               seconds=time.monotonic() - started, summary=summary, rows=rows,
               limitation="training corrections (in-distribution), one chunk at the takeover state, open loop")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print("TAKEOVER_PROBE_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
