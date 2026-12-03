"""CPU diagnostic: does the actor label I_t say anything about the recorded action once the state is known?

TASK-390 2026-11-29 (Claude). The advantage text can only steer the actor if, in similar observations,
positive-labelled frames were followed by different actions than negative-labelled ones. Autonomous
frames only (the critic decides their label; oracle and verified corrections are always positive), every
4th frame with a full 50-step chunk. Targets: the recorded 50x16 action chunk / B0's action s.d.
(same scale as probe_indicator.py). Inputs: the frozen SmolVLM image embeddings of the 3 cameras
(Round04p vla-features), robot state, task one-hot, time.
  1. ridge: chunk ~ observation + task x label, grouped 2-fold CV by family; reports the per-task label
     coefficient (mean |coef| over arm / gripper entries, i.e. the linear pos-neg shift) and the held-out
     error with and without the label.
  2. matching: per task, each frame's nearest frame (PCA-64 observation distance) in another episode
     with the same label and with the opposite label; mean chunk distance cross - same.
Compare with probe_indicator.py's pos_neg of a trained actor. Never trains or evaluates a policy.
Usage: label_action_effect.py --corpus C --labels NPZ --features DIR --b0 DIR --output JSON
"""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from probe_indicator import action_std  # code/
from vla_features import binding, feature_path  # round-04p-paper/

CHUNK = 50


def actions_of(root, cache):
    if root not in cache:
        files = sorted(Path(root).glob("data/*/*.parquet"))
        t = [pq.read_table(f, columns=["action", "episode_index", "frame_index"]) for f in files]
        act = np.concatenate([np.stack(x.column("action").to_numpy(zero_copy_only=False)) for x in t]).astype(np.float64)
        ep = np.concatenate([x.column("episode_index").to_numpy() for x in t])
        fr = np.concatenate([x.column("frame_index").to_numpy() for x in t])
        cache.clear()
        cache[root] = (act, ep, fr)
    return cache[root]


def ridge_fit(x, y, lam):
    a = torch.from_numpy(x)
    g = a.T @ a + lam * torch.eye(a.shape[1], dtype=a.dtype)
    return torch.linalg.solve(g, a.T @ torch.from_numpy(y)).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "labels", "features", "b0", "output"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--ridge", type=float, default=100.0)
    ap.add_argument("--only-round", default=None, help="restrict to autonomous episodes with this corpus round tag (e.g. round06)")
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    started = time.monotonic()
    corpus = json.loads(a.corpus.read_text())["episodes"]
    labels = np.load(a.labels)
    std = action_std(a.b0)
    tasks = sorted({e["task"] for e in corpus if e["source"] == "autonomous" and (a.only_round is None or e.get("round") == a.only_round)},
                   key=lambda t: int(t[1:]))
    rows = defaultdict(list)
    cache = {}
    for e in sorted((e for e in corpus if e["source"] == "autonomous" and (a.only_round is None or e.get("round") == a.only_round)),
                    key=lambda e: e["dataset_root"]):
        n = e["preterminal_actions"]
        lab = labels[f"labels_{e['episode_index']}"]
        t = np.arange(e["actor_start"], n - CHUNK + 1, a.stride)
        if len(t) == 0:
            continue
        with np.load(feature_path(a.features, e), allow_pickle=False) as z:
            assert str(z["binding"]) == binding(e)
            img, state = z["img"][:n].astype(np.float32), z["state"][:n]
        act, ep, fr = actions_of(e["dataset_root"], cache)
        r0 = e["row_start"]
        assert (ep[r0:r0 + n] == e["physical_episode_index"]).all() and (fr[r0:r0 + n] == np.arange(n)).all()
        chunks = np.stack([act[r0 + s:r0 + s + CHUNK] for s in t]) / std  # (k, 50, 16)
        rows["obs"].append(np.concatenate([img[t], state[t]], 1))
        rows["chunk"].append(chunks.reshape(len(t), -1).astype(np.float32))
        rows["label"].append(lab[t])
        rows["task"].append(np.full(len(t), tasks.index(e["task"])))
        rows["time"].append(np.stack([t / e["horizon"], (t / e["horizon"]) ** 2], 1))
        rows["episode"].append(np.full(len(t), e["episode_index"]))
        rows["fold"].append(np.full(len(t), int(hashlib.sha256(e["family"].encode()).hexdigest(), 16) % 2))
        rows["success"].append(np.full(len(t), bool(e["success"])))
    d = {k: np.concatenate(v) for k, v in rows.items()}
    y, lab, task = d["chunk"].astype(np.float64), d["label"].astype(bool), d["task"]
    k = len(y)
    onehot = np.eye(len(tasks))[task]
    obs = d["obs"].astype(np.float64)
    arm = np.zeros((CHUNK, 16), dtype=bool)
    arm[:, :14] = True
    arm = arm.reshape(-1)

    def design(with_label, mu=None, sd=None):
        base = np.concatenate([obs, d["time"], onehot], 1)
        if mu is None:
            mu, sd = base.mean(0), base.std(0) + 1e-6
        base = (base - mu) / sd
        cols = [base, np.ones((k, 1))]
        if with_label:
            cols.append(onehot * lab[:, None])  # task x label: per-task linear shift of the chunk
        return np.concatenate(cols, 1), mu, sd

    out = dict(kind="label-action-effect-v1", corpus=str(a.corpus), labels=str(a.labels), stride=a.stride, only_round=a.only_round,
               ridge=a.ridge, frames=int(k), positive_share=float(lab.mean()), tasks=tasks)
    errs, coefs = {}, []
    for with_label in (False, True):
        pred = np.zeros_like(y)
        x_all, _, _ = design(with_label)
        for f in (0, 1):
            tr, te = d["fold"] != f, d["fold"] == f
            w = ridge_fit(x_all[tr], y[tr], a.ridge)
            pred[te] = x_all[te] @ w
            if with_label:
                coefs.append(w[-len(tasks):])  # (tasks, 800)
        err = np.abs(pred - y)
        errs["with_label" if with_label else "without_label"] = dict(arm=float(err[:, arm].mean()), gripper=float(err[:, ~arm].mean()))
    out["heldout_abs_error"] = errs
    coef = np.mean(coefs, 0)
    out["label_shift_per_task"] = {tasks[i]: dict(arm=float(np.abs(coef[i, arm]).mean()), gripper=float(np.abs(coef[i, ~arm]).mean()),
                                                  positive_share=float(lab[task == i].mean()), frames=int((task == i).sum()))
                                   for i in range(len(tasks))}
    out["label_shift_mean"] = dict(arm=float(np.mean([v["arm"] for v in out["label_shift_per_task"].values()])),
                                   gripper=float(np.mean([v["gripper"] for v in out["label_shift_per_task"].values()])))
    # raw (unadjusted) difference of mean chunks, per task
    raw = []
    for i in range(len(tasks)):
        m = task == i
        if lab[m].any() and (~lab[m]).any():
            raw.append(np.abs(y[m & lab].mean(0) - y[m & ~lab].mean(0)))
    raw = np.mean(raw, 0)
    out["raw_mean_difference"] = dict(arm=float(raw[arm].mean()), gripper=float(raw[~arm].mean()))
    # nearest-neighbour matching in PCA-64 observation space, other episodes only
    z = (obs - obs.mean(0)) / (obs.std(0) + 1e-6)
    _, _, vt = np.linalg.svd(z[:: max(1, k // 20000)], full_matrices=False)
    p = torch.from_numpy(z @ vt[:64].T).float()
    yt = torch.from_numpy(y).float()
    armt = torch.from_numpy(arm)
    match = defaultdict(list)
    for i in range(len(tasks)):
        idx = np.flatnonzero(task == i)
        if len(idx) < 10:
            continue
        pi, ep, li = p[idx], torch.from_numpy(d["episode"][idx]), torch.from_numpy(lab[idx])
        for s in range(0, len(idx), 2048):
            q = slice(s, min(s + 2048, len(idx)))
            dist = torch.cdist(pi[q], pi)
            dist[ep[q][:, None] == ep[None, :]] = float("inf")
            for name, cond in (("same", li[q][:, None] == li[None, :]), ("cross", li[q][:, None] != li[None, :])):
                dd = dist.clone()
                dd[~cond] = float("inf")
                best = dd.argmin(1)
                ok = torch.isfinite(dd.min(1).values)
                diff = (yt[idx[q]] - yt[idx[best]]).abs()
                match[name + "_arm"] += diff[:, armt].mean(1)[ok].tolist()
                match[name + "_gripper"] += diff[:, ~armt].mean(1)[ok].tolist()
                match[name + "_state_distance"] += dd.min(1).values[ok].tolist()
    out["matching"] = {key: float(np.mean(v)) for key, v in match.items()}
    out["matching"]["cross_minus_same_arm"] = out["matching"]["cross_arm"] - out["matching"]["same_arm"]
    out["matching"]["cross_minus_same_gripper"] = out["matching"]["cross_gripper"] - out["matching"]["same_gripper"]
    # the opposite-label neighbour is usually a little farther away; remove what that distance alone explains
    for part in ("arm", "gripper"):
        sd_, sa_ = np.array(match["same_state_distance"]), np.array(match[f"same_{part}"])
        slope, icpt = np.polyfit(sd_, sa_, 1)
        expected = icpt + slope * np.array(match["cross_state_distance"])
        out["matching"][f"cross_minus_same_{part}_distance_adjusted"] = float(np.mean(np.array(match[f"cross_{part}"]) - expected))
    out["seconds"] = time.monotonic() - started
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print("LABEL_ACTION_EFFECT", json.dumps({kk: out[kk] for kk in ("frames", "heldout_abs_error", "label_shift_mean", "raw_mean_difference", "matching")}))


if __name__ == "__main__":
    main()
