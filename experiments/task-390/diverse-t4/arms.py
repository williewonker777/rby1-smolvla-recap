"""Diverse-T4 test arms (TASK-390, Claude, 2026-12-03; fixed before any production diverse rollout and before any test run).

A 2 x 2 design on T4 plus the base policy, every arm evaluated on the same 100 fresh seeds (fresh-seeds/T4.json):
  B0          the base policy (never fine-tuned on T4 rollouts);
  recap-mono  the Round13b T4 RECAP specialist (round-13b-t4: B0 rollouts r0/r1 + v2 corrections, advantage text);
  twin-mono   its no-advantage-text twin on exactly the same data (twin-mono/, train_twin_mono.bash);
  recap-div   RECAP on the Round13b data + 240 speed-diverse B0 rollouts (recap-div/, actor_div_t4.py);
  twin-div    its no-advantage-text twin on exactly the same data (twin-div/, twin_div_t4.py).
"""
from pathlib import Path

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
B0P = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
ARMS = ("B0", "recap-mono", "twin-mono", "recap-div", "twin-div")


def policy(arm):
    if arm == "B0":
        return B0P
    if arm == "recap-mono":
        return E / "round-13b-t4/actor-ready-T4/deploy/pretrained_model"
    if arm in ARMS:
        return V / arm / "actor-ready-T4/deploy/pretrained_model"
    raise ValueError(f"unknown arm {arm}")


def smoke(arm):
    if arm == "B0":
        return None
    if arm == "recap-mono":
        return E / "round-13b-t4/actor-ready-T4/cpu-smoke.json"
    return V / arm / "actor-ready-T4/cpu-smoke.json"
