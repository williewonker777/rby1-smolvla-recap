"""Round13b-T4 fresh confirmation report (TASK-390, Claude, delegated, 2026-12-02; rule fixed before any Round13b rollout).

Reads fresh/{candidate,B0}/T4 (eval.bash: seeds 9580-9619, 40 each, stock evaluator) and writes confirmation-report.json.
Inclusion rule (the only gate before the public score): the specialist's successes > B0's successes on the same 40 seeds.
Reported with it: the paired seed bootstrap (verify_promotion.paired, 10,000 replicates, seed 1000) and the discordant
pairs. public-candidate/run.bash runs the public seeds only when criterion_passed is true.
"""
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
sys.path[:0] = [str(V), str(E / "code")]
import arms  # noqa: E402
from verify_promotion import paired  # noqa: E402

SEEDS = list(range(9580, 9620))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def group(arm):
    folder = V / "fresh" / arm / "T4"
    rows = json.loads((folder / "episodes.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    need([r["seed"] for r in rows] == SEEDS and all(r["task"] == "T4" and type(r["success"]) is bool for r in rows),
         f"{arm}: not the 40 fresh T4 seeds")
    need(Path(summary["policy_path"]).resolve() == Path(arms.policy(arm, "T4")).resolve() and summary["episodes"] == 40
         and summary["successes"] == sum(r["success"] for r in rows), f"{arm}: summary mismatch")
    return np.array([float(r["success"]) for r in rows])


def main():
    need(json.loads((V / "fresh-seeds/T4.json").read_text())["seeds"] == SEEDS, "fresh seed file changed")
    cand, base = group("candidate"), group("B0")
    point, lower = paired(cand[None], base[None])
    doc = dict(kind="round13bt4-fresh-confirmation-report-v1", phase="fresh-confirmation", task="T4", seeds=SEEDS,
               totals=dict(candidate=int(cand.sum()), B0=int(base.sum())), episodes=dict(candidate=40, B0=40),
               discordant=dict(candidate_only=int(((cand == 1) & (base == 0)).sum()), B0_only=int(((cand == 0) & (base == 1)).sum())),
               vs_B0_pp=dict(point=point, lower95=lower),
               criterion="T4 specialist successes > B0 successes on the 40 fresh seeds 9580-9619",
               criterion_passed=bool(cand.sum() > base.sum()))
    (V / "confirmation-report.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
