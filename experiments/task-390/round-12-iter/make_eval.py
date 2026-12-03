"""Round12-iter evaluation files: candidate = B0 + Round12 VLM T3 and T9 specialists + the T7/T10 specialists of the latest
iteration that passed its development screen.

TASK-390 2026-12-01 23:50 (Claude, delegated; fixed before any Round11 result and before any Round12 rollout existed).
T7/T10 rule: the Round11-iter specialists if round-11-iter/development-report.json has criterion_passed true, otherwise the
Round09-vlm specialists. Only the development screen (seeds 9390-9393) decides; a confirmation result never does. Their
groups are reused (same weights, command and seeds). Copies of round-11-iter/{arms.py, report.py, eval.bash} (sha pinned)
with only the replacements below: T3/T9 are evaluated fresh (label eval-round12-*), the other six tasks are B0's groups,
R1/B0 reused as before. Same stock evaluator, seeds, development criterion (candidate > R1 and >= B0) and confirmation
criterion (superiority over B0).
Usage: make_eval.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
PINNED = {"arms.py": "2cf2e25e7a0ffa670f36ebc4bfc31328505d30f3a062492b811e8e6904c9519e",
          "report.py": "72d6d7efbe2344ef900136162d942a8e00f00fd3e4cbac6983da2e06531059ab",
          "eval.bash": "609897d7b6caca2c2571bed94ca4851dee65e7fcc6d81db14a91325ca0586711"}
EDITS = {
    "arms.py": [
        ('"""Round11-iter evaluation populations (round-11-iter/make_eval.py): candidate = B0 + Round09-vlm T3 + Round11 T7/T10.\n',
         '"""Round12-iter evaluation populations (round-12-iter/make_eval.py): candidate = B0 + Round12 T3/T9 + T7/T10 of the\n'
         'latest iteration whose development screen passed (Round11-iter, else Round09-vlm; source_t7_t10()).\n'
         'Round11-iter text: Round11-iter evaluation populations (round-11-iter/make_eval.py): candidate = B0 + Round09-vlm T3 + Round11 T7/T10.\n'),
        ('TARGET = ("T3", "T7", "T10")\n', 'TARGET = ("T3", "T7", "T9", "T10")\nFRESH = ("T3", "T9")  # Round12-iter specialists\n'),
        ('SPEC = {t: (E / "round-09-vlm" if t == "T3" else V) / f"actor-ready-{t}/deploy/pretrained_model" for t in TARGET}\n',
         'def source_t7_t10():\n'
         '    """Fixed 2026-12-01 23:50 before any Round11 result: the Round11 T7/T10 specialists if the Round11 development\n'
         '    screen passed (development seeds only), else the Round09-vlm ones. Returns (folder, stage label prefix)."""\n'
         '    passed = load(E / "round-11-iter/development-report.json")["criterion_passed"]\n'
         '    need(type(passed) is bool, "Round11 development report incomplete")\n'
         '    return (E / "round-11-iter", "eval-round11") if passed else (E / "round-09-vlm", "eval-round9vlm")\n\n\n'
         'def spec(task):\n'
         '    return (V if task in FRESH else source_t7_t10()[0]) / f"actor-ready-{task}/deploy/pretrained_model"\n'),
        ('        return SPEC[task] if task in TARGET else B0P\n', '        return spec(task) if task in TARGET else B0P\n'),
        ('    if arm == "candidate" and task == "T3":  # the Round09-vlm T3 groups, reused\n'
         '        return E / "round-09-vlm" / phase / "candidate", f"eval-round9vlm-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:  # Round11 T7/T10: fresh\n'
         '        return V / phase / "candidate", f"eval-round11-{phase}-candidate"\n',
         '    if arm == "candidate" and task in FRESH:  # Round12 T3/T9: fresh\n'
         '        return V / phase / "candidate", f"eval-round12-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:  # T7/T10: the source iteration\'s own groups, reused\n'
         '        folder, prefix = source_t7_t10()\n'
         '        return folder / phase / "candidate", f"{prefix}-{phase}-candidate"\n'),
        ('        if task not in ("T7", "T10"):\n'
         '            check_group(phase, "candidate", task)  # B0\'s own group, or the Round09-vlm T3 group\n',
         '        if task not in FRESH:\n'
         '            check_group(phase, "candidate", task)  # B0\'s own group, or the T7/T10 source iteration\'s group\n'),
    ],
    "report.py": [
        ('"""Round11-iter results (copy of round-06-spec/report.py, kind round11).',
         '"""Round12-iter results (copy of round-11-iter/report.py, kind round12). Round11-iter text: Round11-iter results (copy of round-06-spec/report.py, kind round11).'),
        ('kind=f"round11-{phase}-report-v1"', 'kind=f"round12-{phase}-report-v1"'),
    ],
    "eval.bash": [
        ('# Round11-iter copy of round-06-spec/eval.bash (round-11-iter/make_eval.py): only the Round11 T7/T10 specialists run;\n'
         '# the T3 groups are Round09-vlm\'s own. Round06-spec text:\n',
         '# Round12-iter copy of round-11-iter/eval.bash (round-12-iter/make_eval.py): only the Round12 T3/T9 specialists run;\n'
         '# the T7/T10 groups are their source iteration\'s own (arms.source_t7_t10). Round11-iter text:\n'
         '# Round11-iter copy of round-06-spec/eval.bash (round-11-iter/make_eval.py): only the Round11 T7/T10 specialists run;\n'
         '# the T3 groups are Round09-vlm\'s own. Round06-spec text:\n'),
        ('jq -e \'.passed==true\' "$e/round-09-vlm/actor-ready-T3/cpu-smoke.json" >/dev/null\nfor task in T7 T10; do jq -e',
         'src="$(cd "$v" && python3 -B -c \'import arms; print(arms.source_t7_t10()[0])\')"\n'
         'for task in T7 T10; do jq -e \'.passed==true\' "$src/actor-ready-$task/cpu-smoke.json" >/dev/null; done\n'
         'for task in T3 T9; do jq -e'),
        ('for task in T7 T10; do\n  label="eval-round11-$phase-candidate-$task"',
         'for task in T3 T9; do\n  label="eval-round12-$phase-candidate-$task"'),
    ],
}


def render(name):
    text = (E / "round-11-iter" / name).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != PINNED[name]:
        raise SystemExit(f"{name}: Round11-iter source changed")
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
