#!/usr/bin/env bash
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
