"""Round11-iter evaluation files: candidate = B0 + the Round09 VLM T3 specialist + the Round11 VLM T7 and T10 specialists.

TASK-390 2026-12-01 (Claude, delegated; fixed before any Round11 rollout existed). The candidate is Round09-vlm's with only
the iterated tasks replaced. Copies of round-06-spec/{arms.py, report.py, eval.bash} (sha pinned) with only the
replacements below: T7/T10 are evaluated fresh (label eval-round11-*), the T3 groups are Round09-vlm's own (same weights,
command and seeds), the other seven tasks are B0's groups, R1/B0 reused as before. Same stock evaluator, seeds,
development criterion (candidate > R1 and >= B0) and confirmation criterion (superiority over B0).
Usage: make_eval.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
PINNED = {"arms.py": "ebf6192b67284eff751b982cdbdc0ac62a3b2e020f46405674c994e49ee3642d",
          "report.py": "a8822e0b8bb7d1d9348777c1036eb16003db71a98233e8f81051cf25ec3ab28f",
          "eval.bash": "131ceb5effd89998ae0fbd41e0c64efb281f501515dfadd88d694a9d7030f0e0"}
EDITS = {
    "arms.py": [
        ('"""Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.',
         '"""Round11-iter evaluation populations (round-11-iter/make_eval.py): candidate = B0 + Round09-vlm T3 + Round11 T7/T10.\n'
         'Round06-spec text: Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.'),
        ('SPEC = {t: V / f"actor-ready-{t}/deploy/pretrained_model" for t in TARGET}',
         'SPEC = {t: (E / "round-09-vlm" if t == "T3" else V) / f"actor-ready-{t}/deploy/pretrained_model" for t in TARGET}'),
        ('    if arm == "candidate" and task in TARGET:\n        return V / phase / "candidate", f"eval-round6spec-{phase}-candidate"\n',
         '    if arm == "candidate" and task == "T3":  # the Round09-vlm T3 groups, reused\n'
         '        return E / "round-09-vlm" / phase / "candidate", f"eval-round9vlm-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:  # Round11 T7/T10: fresh\n'
         '        return V / phase / "candidate", f"eval-round11-{phase}-candidate"\n'),
        ('    for task in TASKS:\n        if task not in TARGET:\n            check_group(phase, "candidate", task)  # = B0\'s own group\n',
         '    for task in TASKS:\n        if task not in ("T7", "T10"):\n'
         '            check_group(phase, "candidate", task)  # B0\'s own group, or the Round09-vlm T3 group\n'),
    ],
    "report.py": [
        ('"""Round06-spec results (copy of round-06-repeat/report.py;',
         '"""Round11-iter results (copy of round-06-spec/report.py, kind round11). Round06-spec text: Round06-spec results (copy of round-06-repeat/report.py;'),
        ('kind=f"round06spec-{phase}-report-v1"', 'kind=f"round11-{phase}-report-v1"'),
    ],
    "eval.bash": [
        ('# Round06-spec unassisted evaluation with the stock evaluator',
         '# Round11-iter copy of round-06-spec/eval.bash (round-11-iter/make_eval.py): only the Round11 T7/T10 specialists run;\n'
         '# the T3 groups are Round09-vlm\'s own. Round06-spec text:\n# Round06-spec unassisted evaluation with the stock evaluator'),
        ('for task in T3 T7 T10; do jq -e', 'jq -e \'.passed==true\' "$e/round-09-vlm/actor-ready-T3/cpu-smoke.json" >/dev/null\nfor task in T7 T10; do jq -e'),
        ('for task in T3 T7 T10; do\n  label="eval-round6spec-$phase-candidate-$task"',
         'for task in T7 T10; do\n  label="eval-round11-$phase-candidate-$task"'),
    ],
}


def render(name):
    text = (E / "round-06-spec" / name).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != PINNED[name]:
        raise SystemExit(f"{name}: Round06-spec source changed")
    for old, new in EDITS[name]:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    check = sys.argv[1:] == ["--check"]
    for name in PINNED:
        t, path = render(name), HERE / name
        if check:
            if path.read_text() != t:
                raise SystemExit(f"{name}: copy differs from its regeneration")
        else:
            if path.exists():
                raise SystemExit(f"{path}: already written")
            path.write_text(t)
            if name.endswith(".bash"):
                path.chmod(0o755)
        print(name, hashlib.sha256(t.encode()).hexdigest())
