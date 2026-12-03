"""Round13-iter fresh paired test report (TASK-390, Claude, delegated, 2026-12-02 20:05 KST; rule fixed before any
Round13 rollout).

Reads fresh/{B0,specialist}/{T7,T10} (fresh-eval.bash: seeds 9620-9659, 40 each, stock evaluator) and writes
confirmation-report.json. Inclusion rule per task (the only gate before the public score): the specialist's successes >
B0's successes on the same 40 seeds. criterion_passed: at least one specialist included. Reported with it: the paired seed
bootstrap per task and pooled over both tasks (verify_promotion.paired, 10,000 replicates, seed 1000) and the discordant
pairs. public-candidate/run.bash runs the public seeds only when criterion_passed is true, for the included tasks
(arms.TARGET).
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

SEEDS = list(range(9620, 9660))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def group(arm, task):
    folder = V / "fresh" / arm / task
    rows = json.loads((folder / "episodes.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    need([r["seed"] for r in rows] == SEEDS and all(r["task"] == task and type(r["success"]) is bool for r in rows),
         f"{arm}/{task}: not the 40 fresh seeds")
    need(Path(summary["policy_path"]).resolve() == Path(arms.policy(arm, task)).resolve() and summary["episodes"] == 40
         and summary["successes"] == sum(r["success"] for r in rows), f"{arm}/{task}: summary mismatch")
    return np.array([float(r["success"]) for r in rows])


def main():
    per_task, specs, bases = {}, [], []
    for task in arms.FRESH_TASKS:
        need(json.loads((V / f"fresh-seeds/{task}.json").read_text())["seeds"] == SEEDS, f"{task}: fresh seed file changed")
        spec, base = group("specialist", task), group("B0", task)
        point, lower = paired(spec[None], base[None])
        per_task[task] = dict(
            totals=dict(specialist=int(spec.sum()), B0=int(base.sum())),
            discordant=dict(specialist_only=int(((spec == 1) & (base == 0)).sum()),
                            B0_only=int(((spec == 0) & (base == 1)).sum())),
            vs_B0_pp=dict(point=point, lower95=lower), included=bool(spec.sum() > base.sum()))
        specs.append(spec)
        bases.append(base)
    point, lower = paired(np.stack(specs), np.stack(bases))
    doc = dict(kind="round13-fresh-confirmation-report-v1", phase="fresh-confirmation", tasks=list(arms.FRESH_TASKS),
               seeds=SEEDS, per_task=per_task,
               pooled=dict(totals=dict(specialist=int(sum(s.sum() for s in specs)), B0=int(sum(b.sum() for b in bases))),
                           vs_B0_pp=dict(point=point, lower95=lower)),
               criterion="per task: Round13 specialist successes > B0 successes on the 40 fresh seeds 9620-9659; "
                         "passed when at least one task is included",
               included=[t for t in arms.FRESH_TASKS if per_task[t]["included"]],
               criterion_passed=any(per_task[t]["included"] for t in arms.FRESH_TASKS))
    (V / "confirmation-report.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
