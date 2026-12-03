"""Round12-iter: correction script for failed rollouts of the T3 VLM specialist and of B0 on T9 (run once).

TASK-390 2026-12-01 (Claude, delegated; pi*0.6 Algorithm 1). T3 next iteration (k=2): the current T3 specialist
(round-09-vlm/actor-ready-T3 -> round-07-vlm, VLM language layers trainable) collects on TRAIN scenes 4000-4039. T9 first
iteration with on-policy repeats (k=1): B0 collects on the same scenes. Every failure gets one scripted correction.
This copy of round-06-repeat/repair_repeats.py changes only the accepted parent policy (one policy identity per task,
checked against the parent manifest's task) and the task list, exactly as round-11-iter/make_repair.py did for T7/T10.
Frozen teacher recipes (T3 grasp, T9 component), failure triggers, replay checks and output layout are unchanged.
Usage: make_repair.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-repeat/repair_repeats.py"
SRC_SHA = "077b88c7e0753c8d9c00e1acb04515634f4c3754e60676ee9a7cffd0a35a52a0"
OUT = HERE / "repair_iter.py"
PARENTS = {"T3": "1d4e417532fcb9b16fc3a8235066628a9e5a9eda4f0882362ce72594e8833ce6",   # round-07-vlm T3 (= Round09 T3)
           "T9": "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"}   # B0
EDITS = [
    ('"""Round06 scripted correction of one failed repeated B0 TRAIN rollout',
     '"""Round12-iter copy of round-06-repeat/repair_repeats.py (make_repair.py lists every change): the parent is a failed\n'
     'TRAIN rollout of the T3 VLM specialist (T3) or of B0 (T9).\nSource text: Round06 scripted correction of one failed repeated B0 TRAIN rollout'),
    ('B0_POLICY_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"\n',
     f'PARENT_POLICY_SHA = {PARENTS!r}  # Round12-iter: the behavior policy per task\n'),
    ('TASKS = ("T3", "T7", "T10")\n', 'TASKS = ("T3", "T9")  # Round12-iter\n'),
    ('m["policy"]["sha256"] == B0_POLICY_SHA', 'm["policy"]["sha256"] == PARENT_POLICY_SHA.get(task)'),
    ('"require a completed failed repeated B0 TRAIN rollout"', '"require a completed failed Round12 behavior-policy TRAIN rollout"'),
]


def render():
    text = SRC.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SRC_SHA:
        raise SystemExit("Round06 correction script changed")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("repair_iter.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("repair_iter.py", hashlib.sha256(t.encode()).hexdigest())
