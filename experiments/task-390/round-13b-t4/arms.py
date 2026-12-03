"""Round13b-T4 evaluation populations (TASK-390, Claude, delegated, 2026-12-02; fixed before any Round13b rollout).

The candidate is B0 with the Round13b T4 specialist on T4 (actor-ready-T4/deploy/pretrained_model) and B0 itself on the
other nine tasks. Only this new specialist enters the candidate: the Round11/12 specialists already have public results
(2026-12-02), so a candidate built from them would no longer be a blind public test. Used by eval.bash/report.py (fresh
confirmation) and public-candidate/{run.bash,report.py} (public score).
"""
from pathlib import Path

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
TASKS = tuple(f"T{i}" for i in range(1, 11))
TARGET = ("T4",)
B0P = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"


def policy(arm, task):
    if task not in TASKS or arm not in ("candidate", "B0"):
        raise ValueError(f"unknown arm/task {arm}/{task}")
    if arm == "candidate" and task in TARGET:
        return V / f"actor-ready-{task}/deploy/pretrained_model"
    return B0P
