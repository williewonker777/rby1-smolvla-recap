"""Round04c (oracle+recovery variant) policy-only results from the stock evaluator's per-episode files.

development: candidate must strictly beat R1 and be at least B0 (40 each).
confirmation: paired task-stratified bootstrap (verify_promotion.paired, 10,000
replicates, seed 1000): vs R1 >= +5 pp with lower95 > 0, vs B0 point >= 0 with
lower95 > -5 pp.
"""
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
sys.path.insert(0, str(E / "code"))
TASKS = [f"T{i}" for i in range(1, 11)]
ARMS = ("candidate", "R1", "B0")


def scores(phase, arm):
    seeds = json.loads((V / f"{phase}-seeds/T1.json").read_text())["seeds"]
    table = np.zeros((10, len(seeds)), dtype=float)
    for k, task in enumerate(TASKS):
        path = V / phase / arm / task / "episodes.json"
        rows = {r["seed"]: r for r in json.loads(path.read_text())}
        if sorted(rows) != sorted(seeds):
            raise ValueError(f"{phase}/{arm}/{task}: seeds {sorted(rows)} != {seeds}")
        table[k] = [float(rows[s]["success"]) for s in seeds]
    return table


def main(phase):
    tables = {arm: scores(phase, arm) for arm in ARMS}
    out = dict(kind=f"round04c-{phase}-report-v1", phase=phase,
               totals={a: int(t.sum()) for a, t in tables.items()},
               episodes={a: int(t.size) for a, t in tables.items()},
               per_task={a: dict(zip(TASKS, map(int, t.sum(1)))) for a, t in tables.items()})
    c, r1, b0 = (tables[a].sum() for a in ARMS)
    if phase == "development":
        out["criterion"] = "candidate > R1 and candidate >= B0"
        out["criterion_passed"] = bool(c > r1 and c >= b0)
    else:
        from verify_promotion import paired
        vr, vb = paired(tables["candidate"], tables["R1"]), paired(tables["candidate"], tables["B0"])
        out["vs_R1_pp"], out["vs_B0_pp"] = dict(point=vr[0], lower95=vr[1]), dict(point=vb[0], lower95=vb[1])
        out["criterion"] = "vs R1 point >= 5 and lower95 > 0; vs B0 point >= 0 and lower95 > -5"
        out["criterion_passed"] = bool(vr[0] >= 4.999999 and vr[1] > 0 and vb[0] >= 0 and vb[1] > -5)
    path = V / f"{phase}-report.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
    return 0 if out["criterion_passed"] else 10


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
