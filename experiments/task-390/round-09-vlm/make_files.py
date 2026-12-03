"""Round09-vlm: candidate = B0 + VLM-trainable RECAP specialists on T3, T7, T10 (run once).

TASK-390 2026-12-01 (Claude, delegated). The Round07 in-distribution checks showed the expert-only T3 specialist does not
beat B0 on its own repeat scenes with 1x or 3x updates (4/20, 6/20 vs 5/20), while the same recipe with the VLM language
layers trainable (round-07-vlm, train_expert_only=false, SigLIP frozen) reached 8/20. pi*0.6 trains its VLM. Fixed here,
before any Round09 evaluation:
- T3: the Round07-vlm specialist itself (round-07-vlm/actor-ready-T3, Round06 data), linked as actor-ready-T3.
- T7: round-07-vlm/actor_vlm.py --task T7 (Round06 data, Round06 labels, 2.12 passes), output actor-raw-T7.
- T10: actor_t10.py = round-08-t10/actor_specialist.py (sha pinned) with train_expert_only=false and record names: the
  aggregated iteration-2 T10 data and labels (pi*0.6 trains pi_l^k on all of D_l), 2.12 passes.
- Evaluation files: copies of round-06-spec/{arms.py, report.py, eval.bash} with only the record/label names changed
  (round6spec -> round9vlm); all three specialists are evaluated fresh, R1/B0 and the other seven tasks reused.
Usage: make_files.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SOURCES = {
    "actor_t10.py": (E / "round-08-t10/actor_specialist.py", "bb57658a27b35ccbf5ba2f8e643a6b18709501b1bf91d30df384a37ade929be8", [
        ('"""Round08-T10 copy of round-06-spec/actor_specialist.py',
         '"""Round09-vlm copy of round-08-t10/actor_specialist.py (round-09-vlm/make_files.py): VLM language layers trainable.\n'
         'Source text: Round08-T10 copy of round-06-spec/actor_specialist.py'),
        ('"--seed=1000", "--wandb.enable=false", "--log_freq=100",',
         '"--seed=1000", "--wandb.enable=false", "--log_freq=100", "--policy.train_expert_only=false",  # Round09-vlm'),
        ('kind="round08t10-from-b0-recap-actor-v1", stage=f"round08t10-{TASK}",',
         'kind="round09vlm-from-b0-recap-actor-v1", stage=f"round09vlm-{TASK}", train_expert_only=False,'),
        ('print("ROUND08T10_ACTOR_PASS", TASK', 'print("ROUND09VLM_ACTOR_PASS", TASK'),
        ('CORPUS = HERE / "corpus.json"  # Round08-T10 corpus\n', 'CORPUS = E / "round-08-t10/corpus.json"  # Round08-T10 corpus\n'),
        ('default=HERE / "labels/value-labels.npz"', 'default=E / "round-08-t10/labels/value-labels.npz"'),
        ('default=HERE / "labels/value-report.json"', 'default=E / "round-08-t10/labels/value-report.json"'),
    ]),
    "arms.py": (E / "round-06-spec/arms.py", "ebf6192b67284eff751b982cdbdc0ac62a3b2e020f46405674c994e49ee3642d", [
        ('"""Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.',
         '"""Round09-vlm evaluation populations (round-09-vlm/make_files.py): candidate = B0 with VLM-trainable specialists on\n'
         'T3, T7, T10 (actor-ready-<task> in this folder; T3 links round-07-vlm). Round06-spec text:\n'
         'Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.'),
        ('f"eval-round6spec-{phase}-candidate"', 'f"eval-round9vlm-{phase}-candidate"'),
    ]),
    "report.py": (E / "round-06-spec/report.py", "a8822e0b8bb7d1d9348777c1036eb16003db71a98233e8f81051cf25ec3ab28f", [
        ('"""Round06-spec results (copy of round-06-repeat/report.py;',
         '"""Round09-vlm results (copy of round-06-spec/report.py, kind round09vlm). Round06-spec text: Round06-spec results (copy of round-06-repeat/report.py;'),
        ('kind=f"round06spec-{phase}-report-v1"', 'kind=f"round09vlm-{phase}-report-v1"'),
    ]),
    "eval.bash": (E / "round-06-spec/eval.bash", "131ceb5effd89998ae0fbd41e0c64efb281f501515dfadd88d694a9d7030f0e0", [
        ('# Round06-spec unassisted evaluation with the stock evaluator',
         '# Round09-vlm copy of round-06-spec/eval.bash (round-09-vlm/make_files.py; label names only). Round06-spec text:\n'
         '# Round06-spec unassisted evaluation with the stock evaluator'),
        ('label="eval-round6spec-$phase-candidate-$task"', 'label="eval-round9vlm-$phase-candidate-$task"'),
    ]),
}


def render(name):
    src, pinned, edits = SOURCES[name]
    text = src.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != pinned:
        raise SystemExit(f"{name}: source changed")
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    check = sys.argv[1:] == ["--check"]
    for name in SOURCES:
        t, path = render(name), HERE / name
        if check:
            if path.read_text() != t:
                raise SystemExit(f"{name}: differs from its regeneration")
        else:
            if path.exists():
                raise SystemExit(f"{path}: already written")
            path.write_text(t)
            if name.endswith(".bash"):
                path.chmod(0o755)
        print(name, hashlib.sha256(t.encode()).hexdigest())
