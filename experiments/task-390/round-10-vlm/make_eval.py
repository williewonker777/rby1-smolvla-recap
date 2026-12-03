"""Round10-vlm evaluation files: candidate = B0 + VLM-trainable specialists on T2, T3, T4, T7, T9, T10.

TASK-390 2026-12-01 (Claude, delegated). T3/T7/T10 are the Round09-vlm specialists (their groups are Round09's own,
label eval-round9vlm-*; any that Round09 did not run are run here with the same label and command); T2/T4/T9 are the
Round10-vlm specialists (fresh groups, label eval-round10vlm-*). T1, T5, T6, T8 keep B0 (B0's reused groups). R1/B0 are
reused as before. Copies of round-06-spec/{arms.py, report.py} (sha pinned) with only the replacements below; eval.bash
is written by this script (same stock evaluator command, seeds, horizons and runstage path as round-06-spec/eval.bash).
Usage: make_eval.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
PINNED = {"arms.py": "ebf6192b67284eff751b982cdbdc0ac62a3b2e020f46405674c994e49ee3642d",
          "report.py": "a8822e0b8bb7d1d9348777c1036eb16003db71a98233e8f81051cf25ec3ab28f"}
EDITS = {
    "arms.py": [
        ('"""Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.',
         '"""Round10-vlm evaluation populations (round-10-vlm/make_eval.py): candidate = B0 with VLM-trainable specialists on\n'
         'T2, T3, T4, T7, T9, T10. Round06-spec text:\n'
         'Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.'),
        ('TARGET = ("T3", "T7", "T10")', 'TARGET = ("T2", "T3", "T4", "T7", "T9", "T10")\nROUND09 = ("T3", "T7", "T10")'),
        ('SPEC = {t: V / f"actor-ready-{t}/deploy/pretrained_model" for t in TARGET}',
         'SPEC = {t: (E / "round-09-vlm" if t in ROUND09 else V) / f"actor-ready-{t}/deploy/pretrained_model" for t in TARGET}'),
        ('    if arm == "candidate" and task in TARGET:\n        return V / phase / "candidate", f"eval-round6spec-{phase}-candidate"\n',
         '    if arm == "candidate" and task in ROUND09:  # the Round09-vlm specialists\' own groups\n'
         '        return E / "round-09-vlm" / phase / "candidate", f"eval-round9vlm-{phase}-candidate"\n'
         '    if arm == "candidate" and task in TARGET:\n        return V / phase / "candidate", f"eval-round10vlm-{phase}-candidate"\n'),
    ],
    "report.py": [
        ('"""Round06-spec results (copy of round-06-repeat/report.py;',
         '"""Round10-vlm results (copy of round-06-spec/report.py, kind round10vlm). Round06-spec text: Round06-spec results (copy of round-06-repeat/report.py;'),
        ('kind=f"round06spec-{phase}-report-v1"', 'kind=f"round10vlm-{phase}-report-v1"'),
    ],
}
EVAL = r'''#!/usr/bin/env bash
# Round10-vlm unassisted evaluation (written by round-10-vlm/make_eval.py; TASK-390, Claude): the stock evaluator command,
# seeds, horizons and runstage path of round-06-spec/eval.bash. Candidate groups come from arms.group: T3/T7/T10 are the
# Round09-vlm groups (run here with Round09's label and command if Round09 did not run them), T2/T4/T9 are fresh.
# Usage: eval.bash development | eval.bash confirmation   (confirmation only after a development pass)
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
phase="${1:?development or confirmation}"
case "$phase" in
  development) n=4; seeds="$e/round-04b-plain/development-seeds";;
  confirmation) n=20; seeds="$e/round-04c-controls/confirmation-seeds";;
  *) exit 2;;
esac
for task in T3 T7 T10; do jq -e '.passed==true' "$e/round-09-vlm/actor-ready-$task/cpu-smoke.json" >/dev/null; done
for task in T2 T4 T9; do jq -e '.passed==true' "$v/actor-ready-$task/cpu-smoke.json" >/dev/null; done
if [[ "$phase" == confirmation ]]; then
  jq -e '.criterion_passed==true' "$v/development-report.json" >/dev/null || { echo "development did not pass"; exit 3; }
fi
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$phase" --check-reused
exec 9>"$v/evaluation.lock"; flock -n 9
cd "$p"
for task in T2 T3 T4 T7 T9 T10; do
  read -r out label policy < <(cd "$v" && python3 -B -c "import arms, sys; o, l = arms.group(sys.argv[1], 'candidate', sys.argv[2]); print(o, l, arms.policy('candidate', sys.argv[2]))" "$phase" "$task")
  label="$label-$task"
  if [[ -s "$out/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
    --seeds-dir "$seeds" --episodes "$n" --policy-path "$policy" --output "$out" \
    --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
  test -s "$out/$task/episodes.json"
  jq -c '{arm:"candidate",task:.task,successes:.successes,episodes:.episodes}' "$out/$task/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$phase"
'''


def render(name):
    if name == "eval.bash":
        return EVAL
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
    for name in ("arms.py", "report.py", "eval.bash"):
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
