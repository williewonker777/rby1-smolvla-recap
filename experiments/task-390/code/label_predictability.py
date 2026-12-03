"""CPU diagnostic: how much of an actor label I_t can be read off the current observation alone?

TASK-390 2026-11-29 (Claude). If a linear probe on the policy's own frozen image embeddings (the
Round04p vla-features cache: SmolVLM vision+connector means of the 3 cameras) plus robot state and task
predicts I_t almost perfectly, the advantage text carries little information the policy does not already
see, and a flow-matching actor can fit the data while ignoring the text. Frames are the actor's own
(actor_from_base.eligible and actor_start: oracle, autonomous, verified-correction suffixes), every 4th.
Grouped 2-fold cross-validation by family (task:seed, so autonomous and recovery episodes from one scene
share a fold), L2 logistic regression (LBFGS). Reported as AUROC/accuracy on held-out families for
  free frames : autonomous frames (the critic decides the label)
  all frames  : plus oracle and verified-correction frames (label fixed to True)
plus the same probe with time/task only (no observation) and a source probe (oracle vs other) for scale.
Never trains or evaluates a policy.
Usage: label_predictability.py --corpus C --labels NPZ --features DIR --output JSON [--stride 4]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from vla_features import binding, feature_path  # round-04p-paper (content-addressed cache)


def auroc(score, y):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks over ties
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit_predict(xtr, ytr, xte, l2):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a = torch.from_numpy((xtr - mu) / sd).float()
    b = torch.from_numpy(ytr.astype(np.float32))
    w = torch.zeros(a.shape[1], requires_grad=True)
    c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, c], lr=1, max_iter=200, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a @ w + c, b) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (torch.from_numpy((xte - mu) / sd).float() @ w + c).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--l2", type=float, default=1e-3)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    started = time.monotonic()
    corpus = json.loads(a.corpus.read_text())["episodes"]
    labels = np.load(a.labels)
    tasks = sorted({e["task"] for e in corpus}, key=lambda t: int(t[1:]))
    rows = []
    for e in corpus:
        if not (e["source"] in ("oracle", "autonomous") or (e["source"] == "scripted_recovery"
                and e.get("correction_verified") is True and e.get("success") is True)):
            continue  # not an actor episode
        n = e["preterminal_actions"]
        lab = labels[f"labels_{e['episode_index']}"]
        assert lab.shape == (n,)
        with np.load(feature_path(a.features, e), allow_pickle=False) as z:
            assert str(z["binding"]) == binding(e)
            img, state = z["img"][:n].astype(np.float32), z["state"][:n]
        t = np.arange(e["actor_start"], n, a.stride)
        forced = np.full(n, e["source"] != "autonomous")  # oracle and verified corrections: fixed True
        fold = int(hashlib.sha256(e["family"].encode()).hexdigest(), 16) % 2
        onehot = np.zeros((len(t), len(tasks)), dtype=np.float32)
        onehot[:, tasks.index(e["task"])] = 1
        timef = np.stack([t / e["horizon"], (t / e["horizon"]) ** 2], 1).astype(np.float32)
        rows.append(dict(obs=np.concatenate([img[t], state[t]], 1), meta=np.concatenate([onehot, timef], 1),
                         y=lab[t], forced=forced[t], oracle=np.full(len(t), e["source"] == "oracle"),
                         fold=np.full(len(t), fold), source=[e["source"]] * len(t)))
    obs = np.concatenate([r["obs"] for r in rows])
    meta = np.concatenate([r["meta"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    forced = np.concatenate([r["forced"] for r in rows])
    oracle = np.concatenate([r["oracle"] for r in rows])
    fold = np.concatenate([r["fold"] for r in rows])
    full = np.concatenate([obs, meta], 1)
    out = dict(kind="label-predictability-v1", corpus=str(a.corpus), labels=str(a.labels), stride=a.stride, l2=a.l2,
               frames=int(len(y)), positive_share=float(y.mean()), forced_share=float(forced.mean()),
               free_positive_share=float(y[~forced].mean()))

    def cv(x, target, mask):
        score = np.zeros(len(target))
        for k in (0, 1):
            tr, te = (fold != k) & mask, (fold == k) & mask
            score[te] = fit_predict(x[tr], target[tr], x[te], a.l2)
        s, t = score[mask], target[mask]
        return dict(auroc=auroc(s, t), accuracy=float(((s > 0) == t).mean()),
                    majority=float(max(t.mean(), 1 - t.mean())), frames=int(mask.sum()))
    free = ~forced
    out["free_frames"] = dict(observation=cv(full, y, free), time_task_only=cv(meta, y, free))
    out["all_frames"] = dict(observation=cv(full, y, np.ones_like(y)), time_task_only=cv(meta, y, np.ones_like(y)))
    out["source_oracle_vs_other"] = cv(full, oracle, np.ones_like(y))
    out["seconds"] = time.monotonic() - started
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print("LABEL_PREDICTABILITY", json.dumps(out))


if __name__ == "__main__":
    main()
