"""Synthetic checks for smooth_labels.py (CPU, no corpus): smoothing, exact zeros, zero floor, runs.

Round04r copy: the same checks plus Monte Carlo advantages (no bootstrap; failed episodes never positive)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smooth_labels as S  # noqa: E402


def episode(n=200, h=200, success=False, task="T1", seed=4040, i=0, calibration=True, source="autonomous"):
    return dict(episode_index=i, preterminal_actions=n, horizon=h, success=success, task=task, seed=seed,
                calibration=calibration, source=source, actor_start=0)


def main():
    from recap_value import terminal_advantages
    e = episode()
    low = S.lower(e)
    # a confidently failed episode: V on the lower bound -> A rounds to +-1e-17, snapped to exactly 0
    a = terminal_advantages(S.smooth(low, e, S.WINDOW), e["preterminal_actions"], e["horizon"], False, 50)
    assert np.abs(a).max() < 1e-9, np.abs(a).max()
    assert np.allclose(S.smooth(low, e, S.WINDOW), low, atol=1e-12, rtol=0)
    ramp = np.linspace(-.8, -.1, 201)
    assert np.allclose(S.smooth(ramp, e, S.WINDOW), ramp, atol=1e-12, rtol=0)  # linear trend kept at both ends
    # smoothing removes frame jitter but keeps a step
    rng = np.random.default_rng(0)
    v = np.clip(np.where(np.arange(201) < 100, -.6, -.2) + rng.normal(0, .05, 201), low, 0)
    s = S.smooth(v, e, S.WINDOW)
    assert np.diff(s).std() < np.diff(v).std() / 3 and s[:80].mean() < -.5 and s[120:].mean() > -.3
    # runs
    assert S.runs(np.array([0, 0, 1, 1, 1, 0], bool)).tolist() == [2, 3, 1]
    assert S.runs(np.array([1], bool)).tolist() == [1]
    # zero floor: calibrators whose 60th percentile is below 0 never make A = 0 positive
    es, src = [], {}
    for k, seed in enumerate(S.SEEDS):
        for t in S.TASKS:
            x = episode(i=len(es), seed=seed, task=t, success=k == 0)
            vals = S.lower(x).copy()
            if k == 0:
                vals = np.linspace(-.9, -.01, 201)  # one successful calibrator with negative advantages
            src[f"values_{x['episode_index']}"] = vals
            es.append(x)
    flags, adv, thr, cal, _ = S.label(es, src)
    assert all(thr[t] >= 0 for t in S.TASKS)
    for x in es:
        z = adv[x["episode_index"]] == 0
        assert not flags[x["episode_index"]][z].any()
    _, _, thr_off, cal_off, _ = S.label(es, src, floor=False)
    assert any(cal_off[t]["percentile_epsilon"] < 0 for t in S.TASKS) or all(thr_off[t] >= 0 for t in S.TASKS)
    # forcing: oracle all positive, verified correction suffix positive
    o = episode(source="oracle")
    assert S.force(o, np.zeros(200, bool)).all()
    c = dict(episode(source="scripted_recovery"), correction_verified=True, actor_start=50)
    g = S.force(c, np.zeros(200, bool))
    assert g[50:].all() and not g[:50].any()
    # Round04r: N spans the episode -> A_t = G_t - V(o_t); a failed episode has G_t on the lower bound
    from recap_value import normalized_returns
    assert S.N_STEP >= 100_000
    v = np.clip(np.linspace(-.7, -.3, 201) + rng.normal(0, .05, 201), low, 0)
    a = terminal_advantages(v, 200, 200, True, S.N_STEP)
    assert np.allclose(a, normalized_returns(200, 200, True)[:-1] - v[:-1])
    f = terminal_advantages(S.smooth(v, e, S.WINDOW), 200, 200, False, S.N_STEP)
    assert (f <= 1e-12).all()
    print("TEST_SMOOTH_LABELS_PASS")


if __name__ == "__main__":
    main()
