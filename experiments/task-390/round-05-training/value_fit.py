"""Round05 critic and actor labels (CPU only; copy of Round04 with new inputs).

Same critic as every earlier round: 8x8 RGB grid of the three cameras + 16D
state + task one-hot, 3-layer MLP, 201 bins, two task/seed-family folds,
AdamW 1e-3, seed 1000, stride 8, batch 128, 1,600 updates per fold.
Same label rule as Round03: OOF values projected onto the legal return range
[-1 + t/(2H), 0], 50-step advantages, task threshold = max(1e-7, 60th
percentile of the latest R6 originals), verified teacher suffix forced
positive. The critic is the mean of four fits with torch seeds 1000-1003
(each fold-wise OOF); on C947 a single fit labeled only 460/600 normal T1
grasp frames positive versus 562/600 for the four-seed mean (Round03 selected
ensemble: 559/600). No prior-round critics are mixed in; the common-row
comparison against the Round04 values is reported only.

Commands:  features  -> rebind Round04 features + extract new episodes
           fit       -> value-fold-*.pt, value-labels.npz, value-report.json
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
sys.path[:0] = [str(E / "code/train-lib"), str(P / "vla_lab/scripts"), str(P / "scripts")]

CORPUS = HERE / "corpus.json"
CACHE = HERE / "value-features"
OUT = HERE / "value"
OLD_CACHE = E / "round-04-training/value-features"
OLD_VALUES = E / "round-04-training/value/value-labels.npz"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4045, 4050))
SEED_MEMBERS = (1000, 1001, 1002, 1003)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def binding(e):
    return hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()


def features():
    from iter_recap_value import cache as extract
    corpus = json.loads(CORPUS.read_text())
    prior = json.loads(Path(corpus["prior_corpus"]).read_text())["episodes"]
    CACHE.mkdir(exist_ok=True)
    fresh, reused = [], 0
    for e in corpus["episodes"]:
        i = e["episode_index"]
        dest = CACHE / f"{i:04d}.npz"
        if dest.exists():
            with np.load(dest) as z:
                need(str(z["binding"]) == binding(e), f"stale feature file {dest}")
            continue
        j = corpus["prior_index"].get(str(i))
        if j is None:
            fresh.append(e)
            continue
        with np.load(OLD_CACHE / f"{j:04d}.npz") as z:
            need(str(z["binding"]) == binding(prior[j]), f"Round04 feature binding mismatch for {j}")
            x = np.array(z["x"], copy=True)
        need(x.shape == (e["preterminal_actions"] + 1, 592) and x.dtype == np.float32 and np.isfinite(x).all(),
             f"bad Round04 feature array {j}")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, x=x, binding=binding(e))
        tmp.rename(dest)
        reused += 1
    print("REBOUND", reused, "EXTRACT", len(fresh), flush=True)
    if fresh:
        extract(dict(episodes=fresh), CACHE)
    print("FEATURES_DONE", len(corpus["episodes"]), flush=True)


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


def fit(updates=1600):
    import torch
    from torch import nn
    from recap_value import normalized_returns, categorical_targets, terminal_advantages, oof_macro_gate
    from iter_recap_value import fold_for
    torch.set_num_threads(2)
    corpus = json.loads(CORPUS.read_text())
    es = corpus["episodes"]
    OUT.mkdir(exist_ok=True)
    need(not any(OUT.glob("value-*")), "value output already exists")
    need([e["episode_index"] for e in es] == list(range(len(es))), "noncanonical indices")
    inputs, targets = {}, {}
    for e in es:
        i = e["episode_index"]
        with np.load(CACHE / f"{i:04d}.npz", allow_pickle=False) as z:
            need(str(z["binding"]) == binding(e), "feature/corpus mismatch")
            need(z["x"].shape == (e["preterminal_actions"] + 1, 592) and np.isfinite(z["x"]).all(), "bad features")
            inputs[i] = torch.from_numpy(np.array(z["x"], copy=True))
        targets[i] = normalized_returns(e["preterminal_actions"], e["horizon"], e["success"])
    # Per-fit loop as in iter_recap_value.run / Round03 raw_fit, repeated for each torch seed.
    members = {}; constants = {}; histories = []; fold_reports = []
    for seed, fold in [(s, f) for s in SEED_MEMBERS for f in (0, 1)]:
        predictions = members.setdefault(seed, {})
        train = [e for e in es if fold_for(e['family']) != fold]
        test = [e for e in es if fold_for(e['family']) == fold]
        if not train or not test or {e['task'] for e in train} != {e['task'] for e in es}:
            raise ValueError('Insufficient task/family support across OOF folds')

        def x(e):
            return torch.cat((inputs[e['episode_index']], torch.nn.functional.one_hot(torch.full((len(inputs[e['episode_index']]),), int(e['task'][1:]) - 1), 10).float()), dim=1)
        tx = torch.cat([x(e)[::8] for e in train])
        ty = torch.cat([torch.as_tensor(categorical_targets(targets[e['episode_index']]))[::8] for e in train]).long()
        mean, std = tx.mean(0), tx.std(0).clamp_min(.01)
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(602, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 201))
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        loss = None
        for step in range(updates):
            idx = torch.randint(len(tx), (128,))
            loss = nn.functional.cross_entropy(model((tx[idx] - mean) / std), ty[idx])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            opt.zero_grad(); loss.backward(); opt.step()
        bins = torch.linspace(-1, 0, 201)
        model.eval()
        with torch.no_grad():
            for e in test:
                i = e['episode_index']; predictions[i] = (model((x(e) - mean) / std).softmax(-1) * bins).sum(-1).numpy()
                constants[i] = float(np.mean([targets[r['episode_index']].mean() for r in train if r['task'] == e['task']]))
        torch.save(dict(model=model.state_dict(), mean=mean, std=std), OUT / f'value-fold-{fold}-seed-{seed}.pt')
        histories.append(dict(seed=seed, fold=fold, loss=float(loss)))
        fold_reports.append(dict(seed=seed, fold=fold, train_episodes=len(train), test_episodes=len(test),
                                 train_families=sorted({e['family'] for e in train}),
                                 test_families=sorted({e['family'] for e in test})))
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
        need(sorted(e["seed"] for e in selected) == list(SEEDS), f"{task}: calibrators must be R6 4045-4049")
        pool = np.concatenate([adv[e["episode_index"]] for e in selected])
        eps = max(1e-7, float(np.percentile(pool, 60)))
        pos = int(np.count_nonzero(pool > eps))
        thresholds[task] = eps
        calibration[task] = dict(episodes=len(selected), frames=len(pool), positive=pos, negative=len(pool) - pos,
                                 epsilon=eps)
    arrays, normal, failed = {}, [], []
    support = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for e in es:
        i = e["episode_index"]
        flags = adv[i] > thresholds[e["task"]]
        if e.get("correction_verified") is True:
            flags[e["actor_start"]:] = True
        arrays[f"labels_{i}"] = flags
        arrays[f"values_{i}"] = values[i]
        if e["source"] == "oracle" and e["task"] == "T1":
            normal.append(flags[47:59])
        if e["source"] == "autonomous" and not e["success"]:
            need(e["preterminal_actions"] == e["horizon"], "failed autonomous episode ended early")
            failed.append(flags[-50:])
        s = support[e["task"]][e["source"]]
        s[0] += int(flags[e["actor_start"]:].sum()); s[1] += int((~flags[e["actor_start"]:]).sum())
    gate = oof_macro_gate(rows)
    # Diagnostic only: kept prior rows vs the values Round04 actually trained R6 with.
    common = {"prior": defaultdict(list), "current": defaultdict(list)}
    with np.load(OLD_VALUES) as old:
        for e, r in zip(es, rows):
            j = corpus["prior_index"].get(str(e["episode_index"]))
            if j is None:
                continue
            for name, pred in (("prior", old[f"values_{j}"]), ("current", r["predictions"])):
                common[name][e["task"]].append(float(np.abs(pred - r["targets"]).mean()))
    common_macro = {k: float(np.mean([np.mean(v) for v in g.values()])) for k, g in common.items()}
    t1 = dict(frames=int(sum(len(x) for x in normal)), positive=int(sum(x.sum() for x in normal)))
    checks = dict(
        oof_beats_task_constants=gate["passed"],
        failed_terminal_never_positive=bool(failed) and not any(x.any() for x in failed),
        task_classes=all(.10 <= c["positive"] / c["frames"] < 1 for c in calibration.values()),
        t1_normal_grasp_support=t1["frames"] > 0 and t1["positive"] / t1["frames"] >= .725,
        legal_support=all(np.all((values[e["episode_index"]] >= -1 + np.arange(e["preterminal_actions"] + 1) / (2 * e["horizon"]) - 1e-12)
                                 & (values[e["episode_index"]] <= 0)) for e in es),
    )
    checks = {k: bool(v) for k, v in checks.items()}
    viable = all(checks.values())
    report = dict(kind="round05-fresh-projected-value-v1", viable=viable, passed=viable, checks=checks,
                  manifest_sha256=sha(CORPUS), episodes=len(es), model_mae=gate["model_mae"],
                  constant_mae=gate["constant_mae"], per_task=gate["per_task"],
                  common_with_round03=dict(episodes=sum(len(v) for v in common["current"].values()),
                                           macro_mae=common_macro),
                  thresholds=thresholds, calibration=calibration, clipped_observations=clipped,
                  normal_grasp_positive_support={"T1": t1},
                  failed_terminal=dict(frames=int(sum(len(v) for v in failed)), positive=int(sum(v.sum() for v in failed))),
                  indicator_support={t: {s: dict(positive=v[0], negative=v[1]) for s, v in d.items()}
                                     for t, d in sorted(support.items())},
                  folds=fold_reports, family_folds={e["family"]: fold_for(e["family"]) for e in es},
                  updates_per_fold=updates, loss=histories, seed_members=list(SEED_MEMBERS))
    if viable:
        np.savez_compressed(OUT / "value-labels.npz", **arrays)
        report["labels_sha256"] = sha(OUT / "value-labels.npz")
    with (OUT / "value-report.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print("VALUE_GATE", viable, json.dumps(checks), flush=True)
    print("MAE", gate["model_mae"], "constant", gate["constant_mae"], "common", json.dumps(common_macro), flush=True)
    return 0 if viable else 10


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["features", "fit"])
    a = ap.parse_args()
    if a.command == "features":
        features()
    else:
        raise SystemExit(fit())
