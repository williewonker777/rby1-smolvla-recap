"""Round11-iter: correction script for failed rollouts of the Round09 VLM specialists on T7 and T10 (run once).

TASK-390 2026-12-01 (Claude, delegated). pi*0.6 Algorithm 1, next iteration for T7 (k=2) and T10 (k=3): the current
specialists (round-09-vlm/actor-ready-T7, -T10; VLM language layers trainable) collect on TRAIN scenes and their failures
get scripted corrections. This copy of round-06-repeat/repair_repeats.py changes only the accepted parent policy (one
policy identity per task, checked against the parent manifest's task) and the task list. Frozen teacher recipes (T7
component, T10 fixture), failure triggers, replay checks and output layout are unchanged.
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
PARENTS = {"T7": "afa31f6aadc33f1ade48699a64437efdc6ad34138698231d58bcf2dab42f4d94",
           "T10": "37937c54633281f1e7cf0c3d1ecd278efa85f308cac41e26731e5e249611d95b"}
EDITS = [
    ('"""Round06 scripted correction of one failed repeated B0 TRAIN rollout',
     '"""Round11-iter copy of round-06-repeat/repair_repeats.py (make_repair.py lists every change): the parent is a failed\n'
     'TRAIN rollout of the Round09 VLM specialist of its task (T7 or T10).\nSource text: Round06 scripted correction of one failed repeated B0 TRAIN rollout'),
    ('B0_POLICY_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"\n',
     f'PARENT_POLICY_SHA = {PARENTS!r}  # Round11-iter: the Round09 VLM specialist per task\n'),
    ('TASKS = ("T3", "T7", "T10")\n', 'TASKS = ("T7", "T10")  # Round11-iter\n'),
    ('m["policy"]["sha256"] == B0_POLICY_SHA', 'm["policy"]["sha256"] == PARENT_POLICY_SHA.get(task)'),
    ('"require a completed failed repeated B0 TRAIN rollout"', '"require a completed failed Round09-specialist TRAIN rollout"'),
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
