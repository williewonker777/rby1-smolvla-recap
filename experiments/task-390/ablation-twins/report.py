"""TASK-390 ablation report: RECAP specialist vs its no-advantage-text twin (same data, same recipe) on the public seeds.

Populations per task (T3, T7, T9, T10), all stock evaluator runs on seeds 100000-100049:
  RECAP = public-candidate/round-12-iter/<task> (the publicly scored candidate's specialist),
  twin  = ablation-twins/public/<task>,
  B0    = runs/public-eval/B0/<task> (2026-11-25).
Reported: successes, paired differences with discordant counts, and the paired task-stratified bootstrap of
verify_promotion.paired (10,000 replicates, seed 1000) per task and pooled over the four tasks. Diagnostic: no gate.
"""
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
sys.path.insert(0, str(E / "code"))
from verify_promotion import paired  # noqa: E402

TASKS = ("T3", "T7", "T9", "T10")
SEEDS = list(range(100000, 100050))
ROOTS = {"RECAP": E / "public-candidate/round-12-iter", "twin": V / "public", "B0": W / "runs/public-eval/B0"}


def table(root):
    out = []
    for t in TASKS:
        rows = {r["seed"]: float(r["success"]) for r in json.loads((root / t / "episodes.json").read_text())}
        if sorted(rows) != SEEDS:
            raise ValueError(f"{root}/{t}: not the 50 public seeds")
        out.append([rows[s] for s in SEEDS])
    return np.array(out)


def compare(a, b):
    point, lower = paired(a, b)
    hi = -paired(b, a)[1]
    return dict(point_pp=point, lower95_pp=lower, upper95_pp=hi,
                a_only=int(((a == 1) & (b == 0)).sum()), b_only=int(((a == 0) & (b == 1)).sum()))


def main():
    T = {k: table(v) for k, v in ROOTS.items()}
    per_task = {}
    for i, t in enumerate(TASKS):
        per_task[t] = dict(successes={k: int(v[i].sum()) for k, v in T.items()},
                           RECAP_vs_twin=compare(T["RECAP"][i:i + 1], T["twin"][i:i + 1]),
                           twin_vs_B0=compare(T["twin"][i:i + 1], T["B0"][i:i + 1]),
                           RECAP_vs_B0=compare(T["RECAP"][i:i + 1], T["B0"][i:i + 1]))
    pooled = dict(successes={k: int(v.sum()) for k, v in T.items()},
                  RECAP_vs_twin=compare(T["RECAP"], T["twin"]), twin_vs_B0=compare(T["twin"], T["B0"]),
                  RECAP_vs_B0=compare(T["RECAP"], T["B0"]))
    doc = dict(kind="task390-ablation-no-advantage-text-v1", tasks=TASKS, seeds="100000-100049",
               populations={k: str(v) for k, v in ROOTS.items()}, per_task=per_task, pooled=pooled,
               question="does the advantage conditioning itself raise success over the same fine-tuning without it?")
    (V / "ablation-report.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(dict(per_task={t: v["successes"] for t, v in per_task.items()}, pooled=pooled)))


if __name__ == "__main__":
    main()
