"""Round08-T10: correction script for failed rollouts of the Round06-spec T10 specialist (run once).

TASK-390 2026-11-30 (Claude, delegated). pi*0.6 Algorithm 1, iteration k=2: data are collected with the current
specialist pi_T10^1 and failures get corrections. The Round06 correction script accepts only B0 parents; this copy
changes only the accepted parent policy (the T10 specialist's policy identity) and the task list (T10). The frozen
teacher recipe (T10 fixture), failure trigger, replay checks and output layout are unchanged.
Writes repair_spec.py = round-06-repeat/repair_repeats.py (sha pinned) with only the replacements below.
Usage: make_repair.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-repeat/repair_repeats.py"
SRC_SHA = "077b88c7e0753c8d9c00e1acb04515634f4c3754e60676ee9a7cffd0a35a52a0"
OUT = HERE / "repair_spec.py"
SPEC_T10_POLICY_SHA = "c3b85d30a93849e330ad4cd5ccc946b0973b3902a73e732e52474e4f8e34ab1e"
EDITS = [
    ('"""Round06 scripted correction of one failed repeated B0 TRAIN rollout',
     '"""Round08-T10 copy of round-06-repeat/repair_repeats.py (make_repair.py lists every change): the parent is a failed\n'
     'TRAIN rollout of the Round06-spec T10 specialist.\nSource text: Round06 scripted correction of one failed repeated B0 TRAIN rollout'),
    ('B0_POLICY_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"\n',
     f'B0_POLICY_SHA = "{SPEC_T10_POLICY_SHA}"  # Round08-T10: the T10 specialist (name kept)\n'),
    ('TASKS = ("T3", "T7", "T10")\n', 'TASKS = ("T10",)  # Round08-T10\n'),
    ('"require a completed failed repeated B0 TRAIN rollout"', '"require a completed failed repeated T10-specialist TRAIN rollout"'),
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
            raise SystemExit("repair_spec.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("repair_spec.py", hashlib.sha256(t.encode()).hexdigest())
