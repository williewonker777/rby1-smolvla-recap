"""Round05p policy-only results from the stock evaluator's per-episode files.

Populations (arms.py, 2026-11-29 14:23): P2 is evaluated; P1 and B0 are their runs of the same stock
command on the same seeds, each task group checked before use.
development (40 each): candidate P2 must be at least P1 and at least B0.
confirmation (200 each): paired task-stratified bootstrap (verify_promotion.paired, 10,000
replicates, seed 1000) against B0, and against P1 when Round04p has confirmation groups.
Criterion = the loop goal (2026-11-29): superiority over B0, point >= +5 pp with lower95 > 0.
The P1 comparison is reported, not gated.
Usage: report.py development|confirmation   |   report.py PHASE --check-reused
"""
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
sys.path[:0] = [str(V), str(E / "code")]
from arms import PHASES, TASKS, arms, check_group, check_reused, seeds  # noqa: E402


def scores(phase, arm):
    order = seeds(phase)
    table = np.zeros((len(TASKS), len(order)), dtype=float)
    for k, task in enumerate(TASKS):
        rows, _ = check_group(phase, arm, task)
        by_seed = {r["seed"]: r for r in rows}
        table[k] = [float(by_seed[s]["success"]) for s in order]
    return table


def main(phase):
    names = arms(phase)
    tables = {arm: scores(phase, arm) for arm in names}
    out = dict(kind=f"round05p-{phase}-report-v1", phase=phase,
               totals={a: int(t.sum()) for a, t in tables.items()},
               episodes={a: int(t.size) for a, t in tables.items()},
               per_task={a: dict(zip(TASKS, map(int, t.sum(1)))) for a, t in tables.items()},
               seeds=seeds(phase), populations={a: str(PHASES[phase]["groups"][a][0]) for a in names})
    c, b0 = tables["candidate"].sum(), tables["B0"].sum()
    if phase == "development":
        out["criterion"] = "candidate >= P1 and candidate >= B0"
        out["criterion_passed"] = bool(c >= tables["P1"].sum() and c >= b0)
    else:
        from verify_promotion import paired
        vb = paired(tables["candidate"], tables["B0"])
        out["vs_B0_pp"] = dict(point=vb[0], lower95=vb[1])
        if "P1" in tables:
            vp = paired(tables["candidate"], tables["P1"])
            out["vs_P1_pp"] = dict(point=vp[0], lower95=vp[1])
        else:
            out["vs_P1_pp"] = None
            out["P1_note"] = "Round04p stopped at development, so P1 has no confirmation groups (reported comparison only)"
        out["criterion"] = "vs B0 point >= 5 and lower95 > 0 (superiority)"
        out["criterion_passed"] = bool(vb[0] >= 4.999999 and vb[1] > 0)
    path = V / f"{phase}-report.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
    return 0 if out["criterion_passed"] else 10


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase not in PHASES:
        raise SystemExit(2)
    if sys.argv[2:] == ["--check-reused"]:
        print("REUSED_ARMS_VERIFIED", phase, check_reused(phase), flush=True)
        raise SystemExit(0)
    raise SystemExit(main(phase))
