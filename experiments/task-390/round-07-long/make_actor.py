"""Round07-long: the Round06-spec T3 specialist recipe with 3x the optimizer updates (diagnostic, run once).

TASK-390 2026-11-30 (Claude, delegated diagnostic). The Round07 in-distribution check found that the Round06-spec
specialists (2.12 passes over their task's data) do not succeed more often than B0 even on the TRAIN scenes whose
repeats and corrections they were trained on (T3 4/20 vs 5/20, T7 6/20 vs 7/20, same noise seeds). Question: is that a
learning-strength limit (two passes do not absorb the successful repeats and the corrections)? This copy changes only
the number of updates (3 x the task's 2.12-pass count, cosine schedule stretched accordingly), the output names and
the init path (the B0 init stays in round-06-spec/init). Same data, labels, batch, LR, warmup, dropout and seed.
Writes actor_long.py = round-06-spec/actor_specialist.py (sha pinned) with only the replacements below.
Usage: make_actor.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-spec/actor_specialist.py"
SRC_SHA = "067f308c2615e4fc"
OUT = HERE / "actor_long.py"
MULT = 3
EDITS = [
    ('INIT = HERE / "init/pretrained_model"  # Round06-spec: B0 weights, config and normalizer\n',
     'INIT = E / "round-06-spec/init/pretrained_model"  # Round07-long: the Round06-spec B0 init, unchanged\n'),
    ('kind="round06spec-from-b0-recap-actor-v1", stage=f"round06spec-{TASK}",',
     'kind="round07long-from-b0-recap-actor-v1", stage=f"round07long-{TASK}", updates_multiplier=MULT,'),
    ('print("ROUND06SPEC_ACTOR_PASS", TASK', 'print("ROUND07LONG_ACTOR_PASS", TASK'),
    ('        STEPS, frames = task_steps()\n', f'        STEPS, frames = task_steps()\n        STEPS *= MULT  # Round07-long: {MULT}x the 2.12-pass update count\n'),
    ('TASK = None  # Round06-spec: the specialist\'s task, set in __main__\n',
     f'TASK = None  # Round06-spec: the specialist\'s task, set in __main__\nMULT = {MULT}  # Round07-long\n'),
]


def render():
    text = SRC.read_text()
    if not hashlib.sha256(text.encode()).hexdigest().startswith(SRC_SHA):
        raise SystemExit("Round06-spec actor changed")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"expected one occurrence of {old[:70]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("actor_long.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("actor_long.py", hashlib.sha256(t.encode()).hexdigest())
