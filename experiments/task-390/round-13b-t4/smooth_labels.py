"""Round13b-T4 copy of round-12-iter/smooth_labels.py (round-13b-t4/make_copies.py lists every change).
Source text: Round12-iter copy of round-11-iter/smooth_labels.py (round-12-iter/make_copies.py lists every change).
Source text: Round11-iter copy of round-08-t10/smooth_labels.py (round-11-iter/make_copies.py lists every change).
Source text: Round08-T10 copy of round-06-repeat/smooth_labels.py (round-08-t10/make_copies.py lists every change).
Source text: Round06 copy of round-04q-smooth/smooth_labels.py (round-06-repeat/make_copies.py lists every change).
Source text: Round04q actor labels: the Round04p critic's values, smoothed in time, with exact zero advantages (CPU).

2026-11-29 18:25 (Claude, delegated design), after the Round04p 20,000-step indicator probe: the
Round04p actor ignored its advantage text (positive-negative action difference 0.007-0.009 action
s.d., one fifth of the sampling spread 0.037-0.043). Its labels are mostly frame noise: in autonomous
episodes they flip 19 times per 100 frames (median run 2 frames) because the critic's value jumps
from frame to frame (s.d. of V(t+1)-V(t) 0.07 against a within-episode s.d. of 0.13; about a third
of the advantage variance is above 1 Hz). Two neighbouring frames share 49 of their 50 actions but
often carry opposite labels, so the text carries almost no information about the action.

Only the labels change; the critic (Round04p OOF values, 2 family folds x 4 seeds), corpus C978,
60th-percentile rule on the R5 calibrators 4040-4044, 50-step advantages, forcing of verified
corrections and of oracle demonstrations (paper Sec. VI-B), and the actor recipe are Round04p's.
 1. V is averaged over a centred 25-frame window (1.7 s, half an action chunk) inside each episode
    (the window shrinks symmetrically at the episode ends) and projected again onto [-1 + t/(2H), 0]
    before the advantages.
 2. |A| < 1e-9 is set to exactly 0. The projection makes confidently failed states give A = 0, and
    float rounding had turned part of them positive in Round04p (A ~ +1e-17 > epsilon = 0: 18% of
    those frames in T7, 29% in T8).
 3. Positive iff A > max(epsilon, 0). With smoothing the 60th percentile fell slightly below zero in
    T3 and T8, which would have made every confidently failed state positive. A state from which the
    critic is sure the task fails is never labelled positive (zero advantage is not an improvement).
Gates (fixed before the labels were computed): reproduce Round04p's labels bit for bit with the three
changes switched off; positive-share separation of autonomous success vs failure frames >= 0.10; every
task's calibrator positive share in [0.10, 1); median label run in autonomous episodes >= 15 frames;
failed terminal frames never positive; smoothed values inside the legal range.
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
sys.path[:0] = [str(W / "lightwheel_rby1_transfer/vla_lab/scripts")]

CORPUS = HERE / "corpus.json"
CORPUS_SHA = "f303cf300557c23af6635043a1b601a151984a0b9e41e23f670dace41cb97461"
SOURCE_LABELS = HERE / "value/value-labels.npz"  # Round06 critic; bound through its report
SOURCE_REPORT = HERE / "value/value-report.json"
OUT = HERE / "labels"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4040, 4045))
WINDOW, ZERO, PERCENTILE, N_STEP = 25, 1e-9, 60, 50


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lower(e):
    return -1 + np.arange(e["preterminal_actions"] + 1) / (2 * e["horizon"])


def smooth(values, e, window):
    v = np.asarray(values, dtype=float)
    need(v.shape == (e["preterminal_actions"] + 1,) and np.isfinite(v).all(), "invalid value vector")
    if window <= 1:
        return v
    # centred window, shrunk symmetrically at the episode ends so that a linear trend (for example
    # a value on the failure bound -1 + t/(2H)) is kept exactly instead of being lifted at the start
    n, half = len(v), window // 2
    t = np.arange(n)
    r = np.minimum(half, np.minimum(t, n - 1 - t))
    c = np.concatenate([[0.0], np.cumsum(v)])
    s = (c[t + r + 1] - c[t - r]) / (2 * r + 1)
    return np.clip(s, lower(e), 0)


def runs(flags):
    edges = np.flatnonzero(flags[1:] != flags[:-1])
    return np.diff(np.concatenate([[-1], edges, [len(flags) - 1]]))


def label(episodes, source, window=WINDOW, zero=ZERO, floor=True, n_step=None):
    """Per-episode actor labels (before forcing), advantages, thresholds and smoothed values."""
    from recap_value import terminal_advantages
    values, adv = {}, {}
    for e in episodes:
        i = e["episode_index"]
        values[i] = smooth(source[f"values_{i}"], e, window)
        a = terminal_advantages(values[i], e["preterminal_actions"], e["horizon"], e["success"],
                                N_STEP if n_step is None else n_step)
        if zero:
            a = np.where(np.abs(a) < zero, 0.0, a)
        adv[i] = a
    thresholds, calibration = {}, {}
    for task in TASKS:
        selected = [e for e in episodes if e["task"] == task and e["calibration"]]
        need(selected and (all(e.get("round") == ("round13b" if task == "T4" else "round12" if task in ("T3", "T9") else "round11") and e["source"] == "autonomous" for e in selected)
                           if task in ("T3", "T4", "T7", "T9", "T10") else sorted(e["seed"] for e in selected) == list(SEEDS)),
             f"{task}: Round13b-T4 calibrators (Round13b B0 rollouts on T4, Round12 rollouts on T3/T9, Round11 rollouts on T7/T10, R5 4040-4044 elsewhere)")
        pool = np.concatenate([adv[e["episode_index"]] for e in selected])
        eps = float(np.percentile(pool, PERCENTILE))
        used = max(eps, 0.0) if floor else eps
        pos = int(np.count_nonzero(pool > used))
        thresholds[task] = used
        calibration[task] = dict(episodes=len(selected), frames=len(pool), positive=pos, negative=len(pool) - pos,
                                 percentile_epsilon=eps, epsilon=used, zero_floor_binds=bool(floor and eps < 0),
                                 zero_advantage_share=float(np.mean(pool == 0)))
    flags = {e["episode_index"]: adv[e["episode_index"]] > thresholds[e["task"]] for e in episodes}
    return flags, adv, thresholds, calibration, values


def force(e, flags):
    flags = flags.copy()
    if e.get("correction_verified") is True:
        flags[e["actor_start"]:] = True
    if e["source"] == "oracle":
        flags[:] = True  # paper Sec. VI-B: "the advantage values are fixed to True for all demonstrations"
    return flags


def build(corpus_path=CORPUS, source_path=SOURCE_LABELS, out=OUT, check_sha=True):
    if check_sha:
        critic = json.loads(SOURCE_REPORT.read_text())
        need(sha(corpus_path) == CORPUS_SHA and critic["viable"] is True and critic["manifest_sha256"] == CORPUS_SHA
             and critic["labels_sha256"] == sha(source_path), "pinned inputs changed")
    es = json.loads(Path(corpus_path).read_text())["episodes"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(source_path, allow_pickle=False) as z:
        source = {k: np.array(z[k]) for k in z.files}
    # Gate 1: the same code with the three changes off gives Round04p's labels exactly.
    old, *_ = label(es, source, window=1, zero=0, floor=False, n_step=50)  # the critic's own 50-step labels
    reproduces = all(np.array_equal(force(e, old[e["episode_index"]]), source[f"labels_{e['episode_index']}"]) for e in es)
    flags, adv, thresholds, calibration, values = label(es, source)
    arrays, outcome, failed, run_medians = {}, {True: [0, 0], False: [0, 0]}, [], []
    support = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    changed = [0, 0]
    for e in es:
        i = e["episode_index"]
        f = flags[i]
        if e["source"] == "autonomous":
            s = f[e["actor_start"]:]
            outcome[bool(e["success"])][0] += int(s.sum())
            outcome[bool(e["success"])][1] += len(s)
            run_medians.append(float(np.median(runs(s))))
            if not e["success"]:
                need(e["preterminal_actions"] == e["horizon"], "failed autonomous episode ended early")
                failed.append(f[-N_STEP:])
        g = force(e, f)
        o = source[f"labels_{i}"]
        changed[0] += int((g[e["actor_start"]:] != o[e["actor_start"]:]).sum())
        changed[1] += len(g) - e["actor_start"]
        arrays[f"labels_{i}"] = g
        arrays[f"values_{i}"] = values[i]
        arrays[f"advantages_{i}"] = adv[i]
        sp = support[e["task"]][e["source"]]
        sp[0] += int(g[e["actor_start"]:].sum())
        sp[1] += int((~g[e["actor_start"]:]).sum())
    shares = {k: v[0] / v[1] for k, v in outcome.items()}
    separation = shares[True] - shares[False]
    median_run = float(np.median(run_medians))
    checks = dict(
        reproduces_round04p=reproduces,
        autonomous_outcome_separation=separation >= .10,
        task_classes=all(.10 <= c["positive"] / c["frames"] < 1 for t, c in calibration.items() if t in ("T4",)),  # Round13b-T4: only T4 labels are used
        label_runs=median_run >= 15,
        failed_terminal_never_positive=bool(failed) and not any(v.any() for v in failed),
        legal_support=all(np.all((values[e["episode_index"]] >= lower(e) - 1e-12) & (values[e["episode_index"]] <= 0)) for e in es),
    )
    checks = {k: bool(v) for k, v in checks.items()}
    viable = all(checks.values())
    positive_set = defaultdict(int)
    for e in es:
        if e["source"] == "scripted_recovery" and not (e.get("correction_verified") is True and e.get("success") is True):
            continue  # critic-only episodes are not actor frames
        g = arrays[f"labels_{e['episode_index']}"][e["actor_start"]:]
        key = e["source"] if e["source"] != "autonomous" else ("autonomous_success" if e["success"] else "autonomous_failure")
        positive_set[key] += int(g.sum())
    total_positive = sum(positive_set.values())
    report = dict(kind="round13bt4-labels-v1", viable=viable, passed=viable, checks=checks,
                  window=WINDOW, zero=ZERO, percentile=PERCENTILE, n_step=N_STEP, zero_floor=True,
                  manifest_sha256=sha(corpus_path), source_labels_sha256=sha(source_path),
                  source_report_sha256=sha(SOURCE_REPORT) if check_sha else None, episodes=len(es),
                  thresholds=thresholds, calibration=calibration,
                  autonomous_outcome=dict(success_positive_share=shares[True], failure_positive_share=shares[False],
                                          separation=separation),
                  autonomous_median_run_frames=median_run,
                  failed_terminal=dict(frames=int(sum(len(v) for v in failed)), positive=int(sum(v.sum() for v in failed))),
                  changed_vs_round04p=dict(frames=changed[1], changed=changed[0], share=changed[0] / changed[1]),
                  positive_set_shares={k: v / total_positive for k, v in sorted(positive_set.items())},
                  indicator_support={t: {s: dict(positive=v[0], negative=v[1]) for s, v in d.items()}
                                     for t, d in sorted(support.items())},
                  oracle_forced_positive=True)
    if viable:
        np.savez_compressed(out / "value-labels.npz", **arrays)
        report["labels_sha256"] = sha(out / "value-labels.npz")
    with (out / "value-report.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print("LABEL_GATE", viable, json.dumps(checks), json.dumps(report["autonomous_outcome"]), median_run, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--n-step", type=int, choices=(50, 100_000), required=True)
    args = p.parse_args()
    N_STEP = args.n_step  # Round06: chosen before the labels (run.bash)
    build(out=args.out)
