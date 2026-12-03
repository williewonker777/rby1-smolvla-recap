"""CPU diagnostic for Round06: does positive conditioning point at the choices that succeeded from the same scene?

TASK-390 2026-11-29 (Claude). In round-06-repeat every TRAIN scene was rolled out 6 times by B0 with
different policy noise, so at t = 0 all repeats share one observation while their outcomes differ. For each
target-task scene with both outcomes: S = recorded first 50-action chunks of the successful repeats,
F = those of the failed repeats. The policy predicts K chunks per condition (positive / negative text, the
same K noise seeds) from that shared observation; B0 predicts K chunks with its plain prompt. Distances are
mean |difference| / B0 action s.d. over arm dims 0-13 (gripper 14-15 reported). Per scene:
  delta(x) = mean_k d(x_k, S) - mean_k d(x_k, F)         (negative = closer to the successful choices)
  direction_correct = delta(positive) < delta(negative)
Also reported: the data's own separation d(S, F) - (d(S, S) + d(F, F)) / 2 (are successful first chunks
different at all?). Not an evaluation; first chunk only.
Usage: probe_repeats.py --policy DIR --b0 DIR --corpus C --output JSON [--k 8] [--seed 1000]
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from probe_indicator import CAMERAS, action_std, load_policy  # noqa: E402

CHUNK = 50


def chunks(dataset_root, n_frames):
    import pyarrow.parquet as pq
    files = sorted(Path(dataset_root).glob("data/*/*.parquet"))
    t = [pq.read_table(f, columns=["action", "frame_index"]) for f in files]
    act = np.concatenate([np.stack(x.column("action").to_numpy(zero_copy_only=False)) for x in t]).astype(np.float64)
    fr = np.concatenate([x.column("frame_index").to_numpy() for x in t])
    assert (fr[:n_frames] == np.arange(n_frames)).all()
    return act[:CHUNK]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--b0", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--tasks", nargs="+", default=None, help="only these tasks' scenes")
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    recap = a.policy.endswith(":recap")
    path = Path(a.policy[:-len(":recap")] if recap else a.policy)
    std = action_std(a.b0)
    corpus = json.loads(a.corpus.read_text())["episodes"]
    scenes = defaultdict(list)
    for e in corpus:
        if e.get("round") == "round06" and e["source"] == "autonomous" and (a.tasks is None or e["task"] in a.tasks):
            scenes[(e["task"], e["seed"])].append(e)
    policy = load_policy(path)
    b0 = load_policy(a.b0)

    def predict(model, obs, text, seed):
        pol, pre, post = model
        o = dict(obs)
        o["task"] = [text]
        pol.reset()
        torch.manual_seed(seed)
        with torch.inference_mode():
            return post(pol.predict_action_chunk(pre(o))).detach().cpu().numpy()[0].astype(np.float64)

    def dist(x, y):
        z = np.abs(x - y) / std
        return float(z[:, :14].mean()), float(z[:, 14:].mean())

    rows = []
    for (task, seed), es in sorted(scenes.items()):
        outcomes = {e["success"] for e in es}
        if outcomes != {True, False}:
            continue
        es = sorted(es, key=lambda e: e["repeat"])
        S = [chunks(e["dataset_root"], e["preterminal_actions"]) for e in es if e["success"]]
        F = [chunks(e["dataset_root"], e["preterminal_actions"]) for e in es if not e["success"]]
        ds = LeRobotDataset("local/probe", root=es[0]["dataset_root"], video_backend="pyav")
        row = ds[0]
        obs = {"observation.state": row["observation.state"][None]}
        obs.update({k: row[k][None] for k in CAMERAS})
        text = es[0]["instruction"]
        preds = {"positive": [predict(policy, obs, text + "\nAdvantage: positive", a.seed + k) for k in range(a.k)],
                 "negative": [predict(policy, obs, text + "\nAdvantage: negative", a.seed + k) for k in range(a.k)],
                 "plain": [predict(policy, obs, text, a.seed + k) for k in range(a.k)],
                 "b0": [predict(b0, obs, text, a.seed + k) for k in range(a.k)]}

        def mean_d(xs, ys, part=0):
            return float(np.mean([dist(x, y)[part] for x in xs for y in ys]))
        delta = {c: mean_d(xs, S) - mean_d(xs, F) for c, xs in preds.items()}
        rows.append(dict(task=task, seed=seed, successes=len(S), failures=len(F), delta=delta,
                         direction_correct=bool(delta["positive"] < delta["negative"]),
                         pos_neg=mean_d(preds["positive"], preds["negative"]),
                         spread=float(np.mean([dist(preds["positive"][k], preds["positive"][(k + 1) % a.k])[0] for k in range(a.k)])),
                         data_separation=mean_d(S, F) - (mean_d(S, S) + mean_d(F, F)) / 2))
        print("SCENE", task, seed, len(S), len(F), json.dumps({k: round(v, 4) for k, v in delta.items()}), rows[-1]["direction_correct"], flush=True)
    summary = {}
    for task in sorted({r["task"] for r in rows}, key=lambda t: int(t[1:])) + ["all"]:
        g = [r for r in rows if task == "all" or r["task"] == task]
        summary[task] = dict(scenes=len(g), direction_correct_share=float(np.mean([r["direction_correct"] for r in g])) if g else None,
                             mean_delta={c: float(np.mean([r["delta"][c] for r in g])) for c in g[0]["delta"]} if g else None,
                             pos_neg=float(np.mean([r["pos_neg"] for r in g])) if g else None,
                             spread=float(np.mean([r["spread"] for r in g])) if g else None,
                             data_separation=float(np.mean([r["data_separation"] for r in g])) if g else None)
    doc = dict(kind="repeat-scene-probe-v1", policy=str(path), recap_text=recap, b0=str(a.b0), corpus=str(a.corpus), k=a.k,
               seed=a.seed, seconds=time.monotonic() - started, summary=summary, scenes=rows,
               limitation="t = 0 shared observation, first chunk only, open loop; not a success evaluation")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print("REPEAT_PROBE_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
