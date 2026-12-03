"""Round13-iter results (copy of round-12-iter/report.py, kind round13). Round12-iter text: Round12-iter results (copy of round-11-iter/report.py, kind round12). Round11-iter text: Round11-iter results (copy of round-06-spec/report.py, kind round11). Round06-spec text: Round06-spec results (copy of round-06-repeat/report.py; candidate = B0 + T3/T7/T10 specialists, see arms.py;
populations come from arms.group per task, the kind is round06spec; criteria unchanged).
Round06 text: Round06 copy of round-04r-mc/report.py (round-06-repeat/make_copies.py lists every change).
Source text: Round04r (copy of round-04q-smooth/report.py). Round04q text: Round04q policy-only results (copy of round-04p-paper/report.py; the confirmation criterion is the
loop goal: superiority over B0, point >= +5 pp and lower95 > 0; the R1 comparison is reported).

Round04p text: policy-only results from the stock evaluator's per-episode files.

Populations (arms.py, 2026-11-29 14:23): the candidate is evaluated; R1 and B0 are their earlier runs of
the same stock command on the same seeds, each task group checked before use.
development: candidate must strictly beat R1 and be at least B0 (40 each).
confirmation: paired task-stratified bootstrap (verify_promotion.paired, 10,000
replicates, seed 1000): vs R1 >= +5 pp with lower95 > 0, vs B0 point >= 0 with
lower95 > -5 pp. The loop goal (superiority over B0) is judged from vs_B0_pp by the supervisors.
Usage: report.py development|confirmation   |   report.py PHASE --check-reused
"""
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
sys.path[:0] = [str(V), str(E / "code")]
from arms import ARMS, PHASES, TASKS, check_group, check_reused, group, seeds  # noqa: E402


def scores(phase, arm):
    order = seeds(phase)
    table = np.zeros((len(TASKS), len(order)), dtype=float)
    for k, task in enumerate(TASKS):
        rows, _ = check_group(phase, arm, task)
        by_seed = {r["seed"]: r for r in rows}
        table[k] = [float(by_seed[s]["success"]) for s in order]
    return table


def main(phase):
    tables = {arm: scores(phase, arm) for arm in ARMS}
    out = dict(kind=f"round13-{phase}-report-v1", phase=phase,
               totals={a: int(t.sum()) for a, t in tables.items()},
               episodes={a: int(t.size) for a, t in tables.items()},
               per_task={a: dict(zip(TASKS, map(int, t.sum(1)))) for a, t in tables.items()},
               seeds=seeds(phase), populations={a: {t: str(group(phase, a, t)[0]) for t in TASKS} for a in ARMS})
    c, r1, b0 = (tables[a].sum() for a in ARMS)
    if phase == "development":
        out["criterion"] = "candidate > R1 and candidate >= B0"
        out["criterion_passed"] = bool(c > r1 and c >= b0)
    else:
        from verify_promotion import paired
        vr, vb = paired(tables["candidate"], tables["R1"]), paired(tables["candidate"], tables["B0"])
        out["vs_R1_pp"], out["vs_B0_pp"] = dict(point=vr[0], lower95=vr[1]), dict(point=vb[0], lower95=vb[1])
        out["criterion"] = "vs B0 point >= 5 and lower95 > 0 (superiority, the loop goal); vs R1 reported"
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
        check_reused(phase)
        print("REUSED_ARMS_VERIFIED", phase, flush=True)
        raise SystemExit(0)
    raise SystemExit(main(phase))
