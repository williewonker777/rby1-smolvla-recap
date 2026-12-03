"""Round10-vlm: VLM-trainable RECAP specialists for the non-target tasks with headroom (run once).

TASK-390 2026-12-01 (Claude, delegated; the user allowed GPU 1 beside GPU 0 at 14:15). Same recipe as round-07-vlm
(round-06-spec/actor_specialist.py + train_expert_only=false, Round06 corpus and labels, 2.12 passes, B0 init), for
tasks whose B0 TRAIN autonomous success in the Round06 corpus is at most 2/3: T2 16/37, T4 24/40, T8 25/39, T9 13/40
(T1 27/39, T5 35/40, T6 36/40 keep B0). Changes against the source: the init path, --policy.train_expert_only=false,
the task choices (any task), --num_workers=2 (host RAM with two trainings at once; sampling is otherwise identical) and the
record names. Writes actor_vlm_all.py = round-06-spec/actor_specialist.py (sha pinned) with only these replacements.
Usage: make_actor.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-spec/actor_specialist.py"
SRC_SHA = "067f308c2615e4fc813ed029a007caaf3c5acb621d6ac651a189c1c377282d86"
OUT = HERE / "actor_vlm_all.py"
EDITS = [
    ('INIT = HERE / "init/pretrained_model"  # Round06-spec: B0 weights, config and normalizer\n',
     'INIT = E / "round-06-spec/init/pretrained_model"  # Round10-vlm: the Round06-spec B0 init, unchanged\n'),
    ('"--batch_size=16", "--num_workers=4",', '"--batch_size=16", "--num_workers=2",  # Round10-vlm: host RAM\n               '),
    ('"--seed=1000", "--wandb.enable=false", "--log_freq=100",',
     '"--seed=1000", "--wandb.enable=false", "--log_freq=100", "--policy.train_expert_only=false",  # Round10-vlm'),
    ('p.add_argument("--task", choices=("T3", "T7", "T10"))', 'p.add_argument("--task", choices=tuple(f"T{i}" for i in range(1, 11)))'),
    ('kind="round06spec-from-b0-recap-actor-v1", stage=f"round06spec-{TASK}",',
     'kind="round10vlm-from-b0-recap-actor-v1", stage=f"round10vlm-{TASK}", train_expert_only=False,'),
    ('print("ROUND06SPEC_ACTOR_PASS", TASK', 'print("ROUND10VLM_ACTOR_PASS", TASK'),
]


def render():
    text = SRC.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SRC_SHA:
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
            raise SystemExit("actor_vlm_all.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("actor_vlm_all.py", hashlib.sha256(t.encode()).hexdigest())
