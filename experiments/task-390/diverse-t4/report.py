"""Diverse-T4 test report (TASK-390, Claude, 2026-12-03; analysis fixed in PROTOCOL.md before any test run).

Reads test/<arm>/T4 for every arm of arms.py (eval.bash: 100 fresh seeds 9700-9799, stock evaluator, horizon 516) and writes
diverse-report.json. Per seed: success (bool) and steps (the evaluator's episode length: the step at which success was
declared, or 516 for a failure), so steps is "time to complete the task" with failures charged the full horizon.
Paired seed bootstrap for every difference: 10,000 resamples of the 100 seeds (numpy default_rng(1000)), 2.5/97.5
percentiles; one shared resample index set for all comparisons, so the interaction uses the same seeds in both pairs.
  primary     recap-div - twin-div, mean steps. The advantage conditioning picks the more efficient behaviour out of
              diverse data iff the upper 95% bound < 0 (RECAP completes T4 faster than the same training without the text).
  secondary   the same for successes (pp) and for steps on seeds where both arms succeeded; the mono pair
              (recap-mono - twin-mono); the interaction (div difference - mono difference); every arm vs B0; throughput.
"""
import json
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(V))
import arms  # noqa: E402

SEEDS = list(range(9700, 9800))
HORIZON = 516
B, RNG_SEED = 10_000, 1000


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(arm):
    folder = V / "test" / arm / "T4"
    rows = json.loads((folder / "episodes.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    need([r["seed"] for r in rows] == SEEDS and all(r["task"] == "T4" and type(r["success"]) is bool for r in rows),
         f"{arm}: not the 100 test seeds")
    need(Path(summary["policy_path"]).resolve() == Path(arms.policy(arm)).resolve() and summary["episodes"] == 100
         and summary["successes"] == sum(r["success"] for r in rows), f"{arm}: summary mismatch")
    need(all((r["steps"] == HORIZON) != r["success"] for r in rows), f"{arm}: steps/success semantics")
    return np.array([float(r["success"]) for r in rows]), np.array([float(r["steps"]) for r in rows])


def ci(values, idx):
    boot = values[idx].mean(axis=1)
    return dict(point=float(values.mean()), lower95=float(np.percentile(boot, 2.5)), upper95=float(np.percentile(boot, 97.5)))


def main():
    need(json.loads((V / "fresh-seeds/T4.json").read_text())["seeds"] == SEEDS, "test seed file changed")
    data = {arm: load(arm) for arm in arms.ARMS}
    idx = np.random.default_rng(RNG_SEED).integers(0, len(SEEDS), size=(B, len(SEEDS)))

    def pair(a, b):
        (sa, ta), (sb, tb) = data[a], data[b]
        both = (sa == 1) & (sb == 1)
        out = dict(steps=ci(ta - tb, idx), success_pp=ci(100 * (sa - sb), idx),
                   discordant=dict(a_only=int(((sa == 1) & (sb == 0)).sum()), b_only=int(((sa == 0) & (sb == 1)).sum())),
                   both_succeeded=int(both.sum()))
        if both.sum() >= 5:
            d = (ta - tb)[both]
            j = np.random.default_rng(RNG_SEED).integers(0, len(d), size=(B, len(d)))
            out["steps_when_both_succeed"] = dict(ci(d, j), median=float(np.median(d)))
        return out

    per_arm = {}
    for arm, (s, t) in data.items():
        win = t[s == 1]
        per_arm[arm] = dict(successes=int(s.sum()), mean_steps=float(t.mean()),
                            success_steps=dict(median=float(np.median(win)), p10=float(np.percentile(win, 10)),
                                               p90=float(np.percentile(win, 90))) if len(win) else None,
                            successes_per_robot_hour=float(s.sum() / (t.sum() / 15 / 3600)))
    div, mono = pair("recap-div", "twin-div"), pair("recap-mono", "twin-mono")
    inter = (data["recap-div"][1] - data["twin-div"][1]) - (data["recap-mono"][1] - data["twin-mono"][1])
    inter_s = 100 * ((data["recap-div"][0] - data["twin-div"][0]) - (data["recap-mono"][0] - data["twin-mono"][0]))
    doc = dict(kind="diverse-t4-test-report-v1", task="T4", seeds="9700-9799", horizon=HORIZON, per_arm=per_arm,
               primary=dict(comparison="recap-div - twin-div, mean steps per episode (failures = 516)", **div["steps"],
                            criterion="upper95 < 0", passed=bool(div["steps"]["upper95"] < 0)),
               recap_vs_twin=dict(diverse=div, monotonous=mono),
               interaction=dict(steps=ci(inter, idx), success_pp=ci(inter_s, idx),
                                meaning="(recap-div - twin-div) - (recap-mono - twin-mono); negative steps = the text helps more with diverse data"),
               vs_B0={arm: pair(arm, "B0") for arm in arms.ARMS if arm != "B0"},
               diversity_effect=dict(recap=pair("recap-div", "recap-mono"), twin=pair("twin-div", "twin-mono")),
               bootstrap=dict(resamples=B, rng_seed=RNG_SEED, unit="seed", percentiles=[2.5, 97.5]))
    (V / "diverse-report.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(dict(per_arm={a: dict(successes=v["successes"], mean_steps=round(v["mean_steps"], 1),
                                            median_success_steps=(v["success_steps"] or {}).get("median")) for a, v in per_arm.items()},
                          primary=doc["primary"], mono_steps=mono["steps"], interaction_steps=doc["interaction"]["steps"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
