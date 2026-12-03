#!/usr/bin/env bash
# Round06-N50 copy of round-06-repeat/eval.bash (candidate names change).
# Source text: Round06 copy of round-04r-mc/eval.bash (candidate names change).
# Source text: Round04r (copy of round-04q-smooth/eval.bash; candidate names change).
# Round04q text: Round04q (copy of round-04p-paper/eval.bash; candidate names change) unassisted policy evaluation with the stock evaluator (15 Hz, 50/50 chunk/replan, original
# success and horizons). Only the candidate runs; R1 and B0 are reused from their earlier runs of the
# same command on the same seeds (arms.py, 2026-11-29 14:23): development 9390-9393, confirmation
# 9560-9579 only after a development pass. The reused groups are checked before the GPU is used.
# Usage: eval.bash development | eval.bash confirmation
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
phase="${1:?development or confirmation}"
case "$phase" in
  development) n=4; seeds="$e/round-04b-plain/development-seeds";;
  confirmation) n=20; seeds="$e/round-04c-controls/confirmation-seeds";;
  *) exit 2;;
esac
cand="$v/actor-ready/deploy/pretrained_model"
jq -e '.passed==true' "$v/actor-ready/cpu-smoke.json" >/dev/null
if [[ "$phase" == confirmation ]]; then
  jq -e '.criterion_passed==true' "$v/development-report.json" >/dev/null || { echo "development did not pass"; exit 3; }
fi
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$phase" --check-reused
exec 9>"$v/evaluation.lock"; flock -n 9
cd "$p"
for i in 1 2 3 4 5 6 7 8 9 10; do
  task="T$i"; label="eval-round6n50-$phase-candidate-$task"
  if [[ -s "$v/$phase/candidate/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
    --seeds-dir "$seeds" --episodes "$n" --policy-path "$cand" --output "$v/$phase/candidate" \
    --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
  test -s "$v/$phase/candidate/$task/episodes.json"
  jq -c '{arm:"candidate",task:.task,successes:.successes,episodes:.episodes}' "$v/$phase/candidate/$task/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$phase"
