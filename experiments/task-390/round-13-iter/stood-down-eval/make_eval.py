"""Round13-iter evaluation files: candidate = B0 + Round13 VLM T7 and T10 specialists + T3/T9 of the latest iteration whose
development screen passed.

TASK-390 2026-12-02 11:00 (Claude, delegated; fixed before any Round12 evaluation and before any Round13 rollout existed).
T3/T9 rule: the Round12-iter specialists if round-12-iter/development-report.json has criterion_passed true; otherwise T3 is
the Round09-vlm specialist (the latest T3 whose screen passed) and T9 is B0 (no T9 specialist ever passed a screen). Only the
development screen decides; a confirmation result never does. Reused groups: same weights, command and seeds. Copies of
round-12-iter/{arms.py, report.py, eval.bash} (sha pinned) with only the replacements below: T7/T10 are evaluated fresh
(label eval-round13-*), R1/B0 reused as before. Same stock evaluator, seeds and criteria. TARGET is computed when arms.py
is imported (after the Round12 evaluation ended, which the Round13 chain requires).
Usage: make_eval.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
PINNED = {"arms.py": "2348cc85eb25fc49c3090e16eb4300bcc07c71434b2f594824789a5ab2c75dea",
          "report.py": "3af8ead24732e5c71a75a00d3a49ef1b5285241ea0fe7421224b01fcfde66ff1",
          "eval.bash": "c8e620748b6cd626be96ae36e51d025c244051df1fc0b95502525bf72375cafa"}
EDITS = {
    "arms.py": [
        ('"""Round12-iter evaluation populations (round-12-iter/make_eval.py):',
         '"""Round13-iter evaluation populations (round-13-iter/make_eval.py): candidate = B0 + Round13 T7/T10 + T3/T9 of the\n'
         'latest iteration whose development screen passed (Round12-iter, else Round09-vlm T3 and B0 on T9; source_t3_t9()).\n'
         'Round12-iter text: Round12-iter evaluation populations (round-12-iter/make_eval.py):'),
        ('TARGET = ("T3", "T7", "T9", "T10")\nFRESH = ("T3", "T9")  # Round12-iter specialists\n',
         'FRESH = ("T7", "T10")  # Round13-iter specialists\n'),
        ('def source_t7_t10():\n'
         '    """Fixed 2026-12-01 23:50 before any Round11 result: the Round11 T7/T10 specialists if the Round11 development\n'
         '    screen passed (development seeds only), else the Round09-vlm ones. Returns (folder, stage label prefix)."""\n'
         '    passed = load(E / "round-11-iter/development-report.json")["criterion_passed"]\n'
         '    need(type(passed) is bool, "Round11 development report incomplete")\n'
         '    return (E / "round-11-iter", "eval-round11") if passed else (E / "round-09-vlm", "eval-round9vlm")\n\n\n'
         'def spec(task):\n'
         '    return (V if task in FRESH else source_t7_t10()[0]) / f"actor-ready-{task}/deploy/pretrained_model"\n',
         'def source_t3_t9():\n'
         '    """Fixed 2026-12-02 11:00 before any Round12 evaluation: the Round12 T3/T9 specialists if the Round12 development\n'
         '    screen passed (development seeds only); otherwise T3 is the Round09-vlm specialist and T9 is B0 (None).\n'
         '    Returns {task: (folder or None, stage label prefix or None)}."""\n'
         '    passed = json.loads((E / "round-12-iter/development-report.json").read_text())["criterion_passed"]\n'
         '    if type(passed) is not bool:\n'
         '        raise ValueError("Round12 development report incomplete")\n'
         '    if passed:\n'
         '        return {"T3": (E / "round-12-iter", "eval-round12"), "T9": (E / "round-12-iter", "eval-round12")}\n'
         '    return {"T3": (E / "round-09-vlm", "eval-round9vlm"), "T9": (None, None)}\n\n\n'
         'TARGET = ("T3", "T7", "T9", "T10") if source_t3_t9()["T9"][0] is not None else ("T3", "T7", "T10")\n\n\n'
         'def spec(task):\n'
         '    return (V if task in FRESH else source_t3_t9()[task][0]) / f"actor-ready-{task}/deploy/pretrained_model"\n'),
        ('    if arm == "candidate" and task in FRESH:  # Round12 T3/T9: fresh\n'
         '        return V / phase / "candidate", f"eval-round12-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:  # T7/T10: the source iteration\'s own groups, reused\n'
         '        folder, prefix = source_t7_t10()\n',
         '    if arm == "candidate" and task in FRESH:  # Round13 T7/T10: fresh\n'
         '        return V / phase / "candidate", f"eval-round13-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:  # T3/T9: the source iteration\'s own groups, reused\n'
         '        folder, prefix = source_t3_t9()[task]\n'),
        ('            check_group(phase, "candidate", task)  # B0\'s own group, or the T7/T10 source iteration\'s group\n',
         '            check_group(phase, "candidate", task)  # B0\'s own group, or the T3/T9 source iteration\'s group\n'),
    ],
    "report.py": [
        ('"""Round12-iter results (copy of round-11-iter/report.py, kind round12).',
         '"""Round13-iter results (copy of round-12-iter/report.py, kind round13). Round12-iter text: Round12-iter results (copy of round-11-iter/report.py, kind round12).'),
        ('kind=f"round12-{phase}-report-v1"', 'kind=f"round13-{phase}-report-v1"'),
    ],
    "eval.bash": [
        ('# Round12-iter copy of round-11-iter/eval.bash (round-12-iter/make_eval.py): only the Round12 T3/T9 specialists run;\n',
         '# Round13-iter copy of round-12-iter/eval.bash (round-13-iter/make_eval.py): only the Round13 T7/T10 specialists run;\n'
         '# the T3/T9 groups are their source iteration\'s own (arms.source_t3_t9). Round12-iter text:\n'
         '# Round12-iter copy of round-11-iter/eval.bash (round-12-iter/make_eval.py): only the Round12 T3/T9 specialists run;\n'),
        ('src="$(cd "$v" && python3 -B -c \'import arms; print(arms.source_t7_t10()[0])\')"\n'
         'for task in T7 T10; do jq -e \'.passed==true\' "$src/actor-ready-$task/cpu-smoke.json" >/dev/null; done\n'
         'for task in T3 T9; do jq -e',
         'while IFS= read -r smoke; do jq -e \'.passed==true\' "$smoke" >/dev/null; done < <(cd "$v" && python3 -B -c \'\n'
         'import arms\n'
         'for t in arms.TARGET:\n'
         '    if t not in arms.FRESH:\n'
         '        print(arms.spec(t).parent.parent / "cpu-smoke.json")\')\n'
         'for task in T7 T10; do jq -e'),
        ('for task in T3 T9; do\n  label="eval-round12-$phase-candidate-$task"',
         'for task in T7 T10; do\n  label="eval-round13-$phase-candidate-$task"'),
    ],
}


def render(name):
    text = (E / "round-12-iter" / name).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != PINNED[name]:
        raise SystemExit(f"{name}: Round12-iter source changed")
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
