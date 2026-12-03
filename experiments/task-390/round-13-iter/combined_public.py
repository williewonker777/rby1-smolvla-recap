"""Round13 stage public verdict (TASK-390, Claude, delegated, 2026-12-02 20:05 KST; composition rule fixed before any
Round13 or Round13b rollout and before the public T10 result of the Round12 candidate was known).

Candidate C13 = B0 + every new specialist that passed its own fresh paired test:
  - the Round13b T4 specialist when round-13b-t4/confirmation-report.json has criterion_passed true (its public group
    public-candidate/round-13b-t4/T4 is reused, not run again);
  - the Round13 T7/T10 specialists included by round-13-iter/confirmation-report.json (public groups
    public-candidate/round-13-iter/<task>, run by public-candidate/run.bash round-13-iter);
  - B0's own public episodes on every other task (runs/public-eval/B0, 296/500).
Criterion: C13 public total > 296. Reported with it: the paired task-stratified bootstrap against B0's public episodes
(verify_promotion.paired via public-candidate/report.py). Strong criterion (added 2026-12-02 22:30, before any Round13b or
Round13 rollout, after the Round12 candidate passed the public 500 with lower95 -0.4): bootstrap lower95 > 0. Writes public-candidate/round-13-iter/combined-public-report.json.
Exit 0 when passed, 10 when not.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
P = E / "public-candidate"
spec = importlib.util.spec_from_file_location("public_report", P / "report.py")
pub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pub)


def main():
    r13b = E / "round-13b-t4"
    sources = {}
    t4_report = r13b / "confirmation-report.json"
    if t4_report.exists() and json.loads(t4_report.read_text())["criterion_passed"] is True:
        sources["T4"] = (P / "round-13b-t4", pub.arms_of(r13b).policy("candidate", "T4"), "round-13b-t4")
    arms13 = pub.arms_of(V)
    for task in arms13.TARGET:
        sources[task] = (P / "round-13-iter", arms13.policy("candidate", task), "round-13-iter")
    cand, base = np.zeros((10, 50)), np.zeros((10, 50))
    for k, task in enumerate(pub.TASKS):
        base[k] = pub.group(pub.B0_PUBLIC, task, pub.B0P)
        cand[k] = pub.group(sources[task][0], task, sources[task][1]) if task in sources else base[k]
    point, lower = pub.paired(cand, base)
    doc = dict(kind="task390-round13-combined-public-v1",
               composition={t: dict(round=s[2], policy=str(s[1])) for t, s in sources.items()},
               totals=dict(candidate=int(cand.sum()), B0=int(base.sum())),
               per_task=dict(candidate=dict(zip(pub.TASKS, map(int, cand.sum(1)))),
                             B0=dict(zip(pub.TASKS, map(int, base.sum(1))))),
               vs_B0_pp=dict(point=point, lower95=lower),
               criterion="B0 + every new specialist that passed its fresh paired test: public total > B0 296/500",
               criterion_passed=bool(cand.sum() > base.sum() and int(base.sum()) == 296),
               strong_criterion="paired task-stratified bootstrap lower95 > 0",
               strong_criterion_passed=bool(lower > 0 and int(base.sum()) == 296))
    out = P / "round-13-iter"
    out.mkdir(exist_ok=True)
    (out / "combined-public-report.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc))
    return 0 if doc["criterion_passed"] else 10


if __name__ == "__main__":
    raise SystemExit(main())
