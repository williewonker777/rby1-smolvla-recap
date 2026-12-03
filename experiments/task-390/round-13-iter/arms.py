"""Round13-iter evaluation populations, fresh-seed protocol (TASK-390, Claude, delegated, 2026-12-02 20:05 KST; fixed
before any Round13 rollout and before the public T10 result of the Round12 candidate was known).

Round13 (T7 k=3 with correction recipe v2, T10 k=4; targets fixed 2026-12-02 06:28, before any public run) was stood
down when Round12 passed confirmation. It is revived after Round13b-T4 with the fresh paired test: each Round13 specialist
and B0 run on the same 40 fresh seeds of its task (fresh-seeds/<task>.json, 9620-9659); a specialist is included when its
successes exceed B0's (fresh_report.py -> confirmation-report.json, per_task.<task>.included).

TARGET (read by public-candidate/{run.bash,report.py}) is the included Round13 specialists; it is empty until
confirmation-report.json exists. On every other task the candidate is B0 itself. The Round13b T4 specialist, when it
passed its own fresh test, is added by combined_public.py with its own public group (not run again).
"""
import json
from pathlib import Path

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
TASKS = tuple(f"T{i}" for i in range(1, 11))
FRESH_TASKS = ("T7", "T10")
B0P = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"


def specialist(task):
    if task not in FRESH_TASKS:
        raise ValueError(f"no Round13 specialist for {task}")
    return V / f"actor-ready-{task}/deploy/pretrained_model"


def _included():
    path = V / "confirmation-report.json"
    if not path.exists():
        return ()
    per_task = json.loads(path.read_text())["per_task"]
    return tuple(t for t in FRESH_TASKS if per_task[t]["included"] is True)


TARGET = _included()


def policy(arm, task):
    """arm: "candidate" (public composition), "specialist" or "B0" (fresh paired test)."""
    if task not in TASKS or arm not in ("candidate", "specialist", "B0"):
        raise ValueError(f"unknown arm/task {arm}/{task}")
    if arm == "specialist":
        return specialist(task)
    if arm == "candidate" and task in TARGET:
        return specialist(task)
    return B0P
