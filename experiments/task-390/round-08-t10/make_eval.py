"""Round08-T10 evaluation files: candidate = B0 + Round06-spec T3/T7 specialists + the Round08-T10 specialist.

TASK-390 2026-12-01 (Claude, delegated). Copies of round-06-spec/{arms.py, report.py, eval.bash} (sha pinned) with only
the replacements below. Only T10 is evaluated fresh; the candidate's T3/T7 groups are the Round06-spec specialists' own
metered groups (same weights, command, seeds), its other seven groups are B0's, and R1/B0 are reused as before. Same
stock evaluator, seeds, development criterion (candidate > R1 and >= B0) and confirmation criterion (superiority over B0).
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
         '"""Round08-T10 evaluation populations (round-08-t10/make_eval.py lists every change): candidate = B0 with the\n'
         'Round06-spec T3/T7 specialists and the Round08-T10 (iteration k=2) T10 specialist.\n'
         'Round06-spec text: Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.'),
        ('SPEC = {t: V / f"actor-ready-{t}/deploy/pretrained_model" for t in TARGET}',
         'SPEC = dict({t: E / "round-06-spec" / f"actor-ready-{t}/deploy/pretrained_model" for t in ("T3", "T7")},\n'
         '            T10=V / "actor-ready-T10/deploy/pretrained_model")  # Round08-T10'),
        ('    if arm == "candidate" and task in TARGET:\n        return V / phase / "candidate", f"eval-round6spec-{phase}-candidate"\n',
         '    if arm == "candidate" and task == "T10":  # Round08-T10: the only fresh group\n'
         '        return V / phase / "candidate", f"eval-round8t10-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:  # T3/T7: the Round06-spec specialists\' own groups, reused\n'
         '        return E / "round-06-spec" / phase / "candidate", f"eval-round6spec-{phase}-candidate"\n'),
        ('    for task in TASKS:\n        if task not in TARGET:\n            check_group(phase, "candidate", task)  # = B0\'s own group\n',
         '    for task in TASKS:\n        if task != "T10":\n'
         '            check_group(phase, "candidate", task)  # B0\'s own group, or a Round06-spec specialist group (T3/T7)\n'),
    ],
    "report.py": [
        ('"""Round06-spec results (copy of round-06-repeat/report.py;',
         '"""Round08-T10 results (copy of round-06-spec/report.py; candidate = B0 + Round06-spec T3/T7 + Round08-T10 T10,\n'
         'see arms.py; the kind is round08t10). Round06-spec text: Round06-spec results (copy of round-06-repeat/report.py;'),
        ('kind=f"round06spec-{phase}-report-v1"', 'kind=f"round08t10-{phase}-report-v1"'),
    ],
    "eval.bash": [
        ('# Round06-spec unassisted evaluation with the stock evaluator',
         '# Round08-T10 copy of round-06-spec/eval.bash (round-08-t10/make_eval.py): only the T10 specialist runs; the T3/T7\n'
         '# groups are the Round06-spec specialists\' own. Round06-spec text:\n# Round06-spec unassisted evaluation with the stock evaluator'),
        ('for task in T3 T7 T10; do jq -e', 'for task in T10; do jq -e'),
        ('for task in T3 T7 T10; do\n  label="eval-round6spec-$phase-candidate-$task"',
         'for task in T10; do\n  label="eval-round8t10-$phase-candidate-$task"'),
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
