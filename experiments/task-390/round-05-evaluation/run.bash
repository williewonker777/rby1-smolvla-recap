#!/usr/bin/env bash
# Round05 unassisted policy evaluation with the stock evaluator (15 Hz, 50/50 chunk/replan, original
# success and horizons). development: 9400-9403; confirmation 9580-9599 only after a development pass.
# Usage: run.bash development | run.bash confirmation
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
phase="${1:?development or confirmation}"
case "$phase" in development) n=4;; confirmation) n=20;; *) exit 2;; esac
cand="$e/round-05-training/specialist-ready/deploy/pretrained_model"
r1="$w/runs/recap-pair/R1/deploy/pretrained_model"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
jq -e '.passed==true' "$e/round-05-training/specialist-ready/cpu-smoke.json" >/dev/null
if [[ "$phase" == confirmation ]]; then
  jq -e '.criterion_passed==true' "$v/development-report.json" >/dev/null || { echo "development did not pass"; exit 3; }
fi
exec 9>"$v/evaluation.lock"; flock -n 9
cd "$p"
for arm in candidate R1 B0; do
  case "$arm" in candidate) pol="$cand";; R1) pol="$r1";; B0) pol="$b0";; esac
  for i in 1 2 3 4 5 6 7 8 9 10; do
    task="T$i"; label="eval-round5-$phase-$arm-$task"
    if [[ -s "$v/$phase/$arm/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
    "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
      --seeds-dir "$v/$phase-seeds" --episodes "$n" --policy-path "$pol" --output "$v/$phase/$arm" \
      --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
    test -s "$v/$phase/$arm/$task/episodes.json"
    jq -c --arg a "$arm" '{arm:$a,task:.task,successes:.successes,episodes:.episodes}' "$v/$phase/$arm/$task/summary.json"
  done
done
python3 "$v/report.py" "$phase"
