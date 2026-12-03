#!/usr/bin/env bash
# Diagnostic: the fixed conditioned anchor (start point of every RECAP specialist) on the same Round04
# development seeds 9380-9383, stock evaluator, positive prompt from its saved processor. Not a candidate.
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
anchor="$e/anchor-ready/deploy/pretrained_model"
test -s "$v/development-report.json"
exec 9>"$v/evaluation.lock"; flock -n 9
cd "$p"
for i in 1 2 3 4 5 6 7 8 9 10; do
  task="T$i"; label="eval-round4-development-anchor-$task"
  if [[ -s "$v/development/anchor/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
    --seeds-dir "$v/development-seeds" --episodes 4 --policy-path "$anchor" --output "$v/development/anchor" \
    --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
  jq -c '{arm:"anchor",task:.task,successes:.successes,episodes:.episodes}' "$v/development/anchor/$task/summary.json"
done
jq -s 'map(.successes)|add' "$v"/development/anchor/T*/summary.json
