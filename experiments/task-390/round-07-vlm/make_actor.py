"""Round07-vlm: the Round06-spec T3 specialist recipe with the VLM language layers trainable (diagnostic, run once).

TASK-390 2026-12-01 (Claude, delegated diagnostic). On their own repeat scenes the T3 specialists did not beat B0 with
2.12 passes (4/20 vs 5/20) or with 3x the updates (Round07-long, 6/20 vs 5/20), so learning strength is not the limit.
pi*0.6 trains its VLM (the advantage text passes through trained layers); SmolVLA here trains only the action expert
(train_expert_only=true, 100M of 450M parameters). This copy changes only that: --policy.train_expert_only=false
(the SigLIP vision encoder stays frozen, freeze_vision_encoder=true), plus the init path (the Round06-spec B0 init) and
the record names. Same data, labels, steps (2.12 passes), batch, LR, schedule, dropout, seed and 12 GiB process cap.
Writes actor_vlm.py = round-06-spec/actor_specialist.py (sha pinned) with only the replacements below.
Usage: make_actor.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-spec/actor_specialist.py"
SRC_SHA = "067f308c2615e4fc813ed029a007caaf3c5acb621d6ac651a189c1c377282d86"
OUT = HERE / "actor_vlm.py"
EDITS = [
    ('INIT = HERE / "init/pretrained_model"  # Round06-spec: B0 weights, config and normalizer\n',
     'INIT = E / "round-06-spec/init/pretrained_model"  # Round07-vlm: the Round06-spec B0 init, unchanged\n'),
    ('"--seed=1000", "--wandb.enable=false", "--log_freq=100",',
     '"--seed=1000", "--wandb.enable=false", "--log_freq=100", "--policy.train_expert_only=false",  # Round07-vlm'),
    ('kind="round06spec-from-b0-recap-actor-v1", stage=f"round06spec-{TASK}",',
     'kind="round07vlm-from-b0-recap-actor-v1", stage=f"round07vlm-{TASK}", train_expert_only=False,'),
    ('print("ROUND06SPEC_ACTOR_PASS", TASK', 'print("ROUND07VLM_ACTOR_PASS", TASK'),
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
            raise SystemExit("actor_vlm.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("actor_vlm.py", hashlib.sha256(t.encode()).hexdigest())
