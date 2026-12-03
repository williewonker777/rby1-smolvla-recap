"""Round13b-T4 copy of round-12-iter/value_fit.py (round-13b-t4/make_copies.py lists every change).
Source text: Round12-iter copy of round-11-iter/value_fit.py (round-12-iter/make_copies.py lists every change).
Source text: Round11-iter copy of round-08-t10/value_fit.py (round-11-iter/make_copies.py lists every change).
Source text: Round08-T10 copy of round-06-repeat/value_fit.py (round-08-t10/make_copies.py lists every change).
Source text: Round06 copy of round-04p-paper/value_fit.py (round-06-repeat/make_copies.py lists every change).
Source text: Round04p critic and actor labels on the unchanged Round04 corpus C978 (CPU only).

Changed from round-04-training/value_fit.py, and nothing else:
* input (paper item 2): SmolVLA's own frozen image embeddings (vla_features.py, 3 x 960)
  + 16D state + task one-hot, instead of the 8x8 RGB grid; first layer 2906 -> 256.
* threshold (paper item 6): epsilon = 60th percentile of the latest R5 autonomous
  advantages per task, with no 1e-7 floor (paper App. A-F: about 40% of the latest
  rollouts positive). Because a floor-free rule can mark an accurately predicted failure
  as positive, failed_terminal_never_positive is reported, not gated.
Kept: 201 bins on [-1, 0], returns -1/step and -H on failure over 2H, two task/seed
family OOF folds, mean of four fits (torch seeds 1000-1003), AdamW 1e-3, stride 8,
batch 128, 1,600 updates per fold, projection onto [-1 + t/(2H), 0], 50-step
advantages, verified teacher suffix forced positive, the other gates.
2026-11-29 16:37 (after the first fit failed t1_normal_grasp_support, before any actor training):
scripted-teacher (oracle) frames are forced positive, like the verified teacher corrections. The
critic predicts the privileged teacher's own returns (oracle advantage median 0.0002, IQR about
+-0.0025), so the percentile rule labelled teacher frames at random where epsilon = 0 and almost all
negative where epsilon > 0 (T1 5%, T4 2%, T6 1.5%; T1 normal grasp 6/600). The T1 grasp share of the
critic's own labels is now reported, and the gate it held is replaced by autonomous outcome
separation: the positive share of successful-episode frames minus that of failed-episode frames
>= 0.10 (fixed before the refit; Round04's 8x8 critic gave 0.558 - 0.266).
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
sys.path[:0] = [str(P / "vla_lab/scripts"), str(P / "scripts")]

CORPUS = HERE / "corpus.json"
CORPUS_SHA = "f303cf300557c23af6635043a1b601a151984a0b9e41e23f670dace41cb97461"
OLD_LABELS = E / "round-04-training/value/value-labels.npz"
OLD_LABELS_SHA = "37dfb85a4a615e4e23b7bc746954f66b0bb359471fab5058955ad10c92832c1d"
CACHE = HERE / "vla-features"
OUT = HERE / "value"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4040, 4045))
SEED_MEMBERS = (1000, 1001, 1002, 1003)
IN_DIM = 3 * 960 + 16 + 10


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


sys.path.insert(0, str(HERE))
from vla_features import binding, feature_path  # noqa: E402  (content-addressed feature cache)


def project(values, e):
    from recap_value import normalized_returns
    n, h = e["preterminal_actions"], e["horizon"]
    raw = np.asarray(values, dtype=float)
    need(raw.shape == (n + 1,) and np.isfinite(raw).all(), "invalid raw value vector")
    lower = -1 + np.arange(n + 1) / (2 * h)
    projected = np.clip(raw, lower, 0)
    target = normalized_returns(n, h, e["success"])
    need(np.all(abs(projected - target) <= abs(raw - target) + 1e-12), "projection increased error")
    return projected, target, int(np.count_nonzero(projected != raw))


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def auroc(scores, labels):
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg):
        return None
    wins = (pos[:, None] > neg[None, :]).sum() + .5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def fit(updates=1600, cache=CACHE, out=OUT, corpus_path=CORPUS, check_sha=True, old_labels=None):
    import torch
    from torch import nn
    from recap_value import normalized_returns, categorical_targets, terminal_advantages, oof_macro_gate
    from iter_recap_value import fold_for
    torch.set_num_threads(2)
    if check_sha:
        need(sha(corpus_path) == CORPUS_SHA, "corpus changed")
    corpus = json.loads(Path(corpus_path).read_text())
    es = corpus["episodes"]
    out.mkdir(exist_ok=True)
    need(not any(out.glob("value-*")), "value output already exists")
    need([e["episode_index"] for e in es] == list(range(len(es))), "noncanonical indices")
    inputs, targets = {}, {}
    for e in es:
        i = e["episode_index"]
        with np.load(feature_path(cache, e), allow_pickle=False) as z:
            need(str(z["binding"]) == binding(e), "feature/corpus mismatch")
            n = e["preterminal_actions"] + 1
            need(z["img"].shape == (n, 2880) and z["state"].shape == (n, 16), "bad feature shape")
            img, state = np.array(z["img"], np.float16), np.array(z["state"], np.float32)
            need(np.isfinite(img).all() and np.isfinite(state).all(), "nonfinite features")
            inputs[i] = (torch.from_numpy(img), torch.from_numpy(state))
        targets[i] = normalized_returns(e["preterminal_actions"], e["horizon"], e["success"])

    def x(e):
        img, state = inputs[e["episode_index"]]
        task = torch.nn.functional.one_hot(torch.full((len(img),), int(e["task"][1:]) - 1), 10).float()
        return torch.cat((img.float(), state, task), dim=1)

    members, constants, histories, fold_reports = {}, {}, [], []
    for seed, fold in [(s, f) for s in SEED_MEMBERS for f in (0, 1)]:
        predictions = members.setdefault(seed, {})
        train = [e for e in es if fold_for(e["family"]) != fold]
        test = [e for e in es if fold_for(e["family"]) == fold]
        need(train and test and {e["task"] for e in train} == {e["task"] for e in es},
             "insufficient task/family support across OOF folds")
        tx = torch.cat([x(e)[::8] for e in train])
        ty = torch.cat([torch.as_tensor(categorical_targets(targets[e["episode_index"]]))[::8] for e in train]).long()
        need(tx.shape[1] == IN_DIM, "unexpected input width")
        mean, std = tx.mean(0), tx.std(0).clamp_min(.01)
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(IN_DIM, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 201))
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        loss = None
        for step in range(updates):
            idx = torch.randint(len(tx), (128,))
            loss = nn.functional.cross_entropy(model((tx[idx] - mean) / std), ty[idx])
            need(bool(torch.isfinite(loss)), "nonfinite loss")
            opt.zero_grad(); loss.backward(); opt.step()
        bins = torch.linspace(-1, 0, 201)
        model.eval()
        with torch.no_grad():
            for e in test:
                i = e["episode_index"]
                predictions[i] = (model((x(e) - mean) / std).softmax(-1) * bins).sum(-1).numpy()
                constants[i] = float(np.mean([targets[r["episode_index"]].mean() for r in train if r["task"] == e["task"]]))
        torch.save(dict(model=model.state_dict(), mean=mean, std=std), out / f"value-fold-{fold}-seed-{seed}.pt")
        histories.append(dict(seed=seed, fold=fold, loss=float(loss)))
        fold_reports.append(dict(seed=seed, fold=fold, train_episodes=len(train), test_episodes=len(test),
                                 train_families=sorted({e["family"] for e in train}),
                                 test_families=sorted({e["family"] for e in test})))
        print("FIT", seed, fold, float(loss), flush=True)
    need(all(set(m) == set(inputs) for m in members.values()), "incomplete OOF predictions")
    predictions = {i: np.mean([members[s][i] for s in SEED_MEMBERS], axis=0) for i in inputs}

    values, adv, rows, clipped = {}, {}, [], 0
    for e in es:
        i = e["episode_index"]
        v, target, c = project(predictions[i], e)
        clipped += c
        values[i] = v
        adv[i] = terminal_advantages(v, e["preterminal_actions"], e["horizon"], e["success"], 50)
        rows.append(dict(task=e["task"], episode_id=str(i), targets=target, predictions=v,
                         training_fold_mean=constants[i]))
    thresholds, calibration = {}, {}
    for task in TASKS:
        selected = [e for e in es if e["task"] == task and e["calibration"]]
        need(selected and (all(e.get("round") == ("round13b" if task == "T4" else "round12" if task in ("T3", "T9") else "round11") and e["source"] == "autonomous" for e in selected)
                           if task in ("T3", "T4", "T7", "T9", "T10") else sorted(e["seed"] for e in selected) == list(SEEDS)),
             f"{task}: Round13b-T4 calibrators (Round13b B0 rollouts on T4, Round12 rollouts on T3/T9, Round11 rollouts on T7/T10, R5 4040-4044 elsewhere)")
        pool = np.concatenate([adv[e["episode_index"]] for e in selected])
        eps = float(np.percentile(pool, 60))  # paper rule, no floor
        pos = int(np.count_nonzero(pool > eps))
        thresholds[task] = eps
        calibration[task] = dict(episodes=len(selected), frames=len(pool), positive=pos, negative=len(pool) - pos,
                                 epsilon=eps, floor_would_bind=bool(eps < 1e-7))
    arrays, normal, failed = {}, [], []
    outcome = {True: [0, 0], False: [0, 0]}  # autonomous actor frames: [positive, frames] by success
    support = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for e in es:
        i = e["episode_index"]
        flags = adv[i] > thresholds[e["task"]]
        if e["source"] == "oracle" and e["task"] == "T1":
            normal.append(flags[47:59].copy())  # the critic's own label, before forcing
        if e["source"] == "autonomous":
            outcome[bool(e["success"])][0] += int(flags[e["actor_start"]:].sum())
            outcome[bool(e["success"])][1] += len(flags) - e["actor_start"]
        if e.get("correction_verified") is True:
            flags[e["actor_start"]:] = True
        if e["source"] == "oracle":
            flags[:] = True  # scripted teacher = expert data, forced positive like corrections
        arrays[f"labels_{i}"] = flags
        arrays[f"values_{i}"] = values[i]
        if e["source"] == "autonomous" and not e["success"]:
            need(e["preterminal_actions"] == e["horizon"], "failed autonomous episode ended early")
            failed.append(flags[-50:])
        s = support[e["task"]][e["source"]]
        s[0] += int(flags[e["actor_start"]:].sum()); s[1] += int((~flags[e["actor_start"]:]).sum())
    gate = oof_macro_gate(rows)
    # Diagnostics only: same rows with the Round04 8x8 critic, and early success discrimination.
    old_mae, new_mae, old_pos, agree = defaultdict(list), defaultdict(list), defaultdict(lambda: [0, 0]), [0, 1e-300]
    if old_labels is not None:
        need(sha(old_labels) == OLD_LABELS_SHA, "Round04 labels changed")
    with (np.load(old_labels) if old_labels is not None else _Null()) as old:
        for e, r in zip(es, rows) if old is not None else ():
            i = e["episode_index"]
            old_mae[e["task"]].append(float(np.abs(old[f"values_{i}"] - r["targets"]).mean()))
            new_mae[e["task"]].append(float(np.abs(r["predictions"] - r["targets"]).mean()))
            o = old[f"labels_{i}"][e["actor_start"]:]; m = arrays[f"labels_{i}"][e["actor_start"]:]
            old_pos[e["source"]][0] += int(o.sum()); old_pos[e["source"]][1] += len(o)
            agree[0] += int((o == m).sum()); agree[1] += len(o)
    early = [e for e in es if e["source"] == "autonomous"]
    discrimination = dict(
        autonomous_episodes=len(early),
        auroc_mean_value_first_100=auroc([values[e["episode_index"]][:100].mean() for e in early], [e["success"] for e in early]),
        auroc_value_at_t50=auroc([values[e["episode_index"]][min(50, e["preterminal_actions"])] for e in early],
                                 [e["success"] for e in early]),
    )
    source_positive = {}
    for source in ("oracle", "autonomous", "scripted_recovery"):
        p_ = sum(v[source][0] for v in support.values()); n_ = sum(v[source][0] + v[source][1] for v in support.values())
        source_positive[source] = dict(positive=p_, frames=n_, share=p_ / n_ if n_ else None,
                                       round04_share=old_pos[source][0] / old_pos[source][1] if old_pos[source][1] else None)
    t1 = dict(frames=int(sum(len(v) for v in normal)), positive=int(sum(v.sum() for v in normal)))
    shares = {k: v[0] / v[1] for k, v in outcome.items()}
    separation = shares[True] - shares[False]
    checks = dict(
        oof_beats_task_constants=gate["passed"],
        task_classes=all(.10 <= c["positive"] / c["frames"] < 1 for c in calibration.values()),
        autonomous_outcome_separation=separation >= .10,
        legal_support=all(np.all((values[e["episode_index"]] >= -1 + np.arange(e["preterminal_actions"] + 1) / (2 * e["horizon"]) - 1e-12)
                                 & (values[e["episode_index"]] <= 0)) for e in es),
    )
    checks = {k: bool(v) for k, v in checks.items()}
    viable = checks["oof_beats_task_constants"] and checks["legal_support"]  # Round06: critic gates only
    report = dict(kind="round13bt4-vla-embedding-value-v1", viable=viable, passed=viable, checks=checks,
                  diagnostics=dict(failed_terminal_never_positive=bool(failed) and not any(v.any() for v in failed),
                                   discrimination=discrimination, source_positive=source_positive,
                                   label_agreement_with_round04=agree[0] / agree[1],
                                   macro_mae=dict(round04_8x8=float(np.mean([np.mean(v) for v in old_mae.values()])) if old_mae else None,
                                                  round04p_vla=float(np.mean([np.mean(v) for v in new_mae.values()])) if new_mae else None)),
                  manifest_sha256=sha(corpus_path), episodes=len(es), model_mae=gate["model_mae"],
                  constant_mae=gate["constant_mae"], per_task=gate["per_task"],
                  thresholds=thresholds, calibration=calibration, clipped_observations=clipped,
                  normal_grasp_positive_support={"T1": t1, "note": "critic label before the oracle forcing; reported only"},
                  oracle_forced_positive=True,
                  autonomous_outcome=dict(success_positive_share=shares[True], failure_positive_share=shares[False],
                                          separation=separation),
                  failed_terminal=dict(frames=int(sum(len(v) for v in failed)), positive=int(sum(v.sum() for v in failed))),
                  indicator_support={t: {s: dict(positive=v[0], negative=v[1]) for s, v in d.items()}
                                     for t, d in sorted(support.items())},
                  folds=fold_reports, family_folds={e["family"]: fold_for(e["family"]) for e in es},
                  updates_per_fold=updates, loss=histories, seed_members=list(SEED_MEMBERS),
                  features=dict(kind="smolvla-frozen-siglip-connector-mean", dims=2880, b0_vision_equals_base=True))
    if viable:
        np.savez_compressed(out / "value-labels.npz", **arrays)
        report["labels_sha256"] = sha(out / "value-labels.npz")
    with (out / "value-report.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print("VALUE_GATE", viable, json.dumps(checks), flush=True)
    print("MAE", gate["model_mae"], "constant", gate["constant_mae"], json.dumps(report["diagnostics"]), flush=True)
    return 0 if viable else 10


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["fit"])
    ap.parse_args()
    raise SystemExit(fit())
