#!/usr/bin/env bash
# Diverse-T4 test (TASK-390, Claude, 2026-12-03; fixed before any test run). Every arm of arms.py runs on the same 100 fresh
# T4 seeds 9700-9799 (fresh-seeds/T4.json; never evaluated or trained on) with the stock evaluator, stock horizon (516),
# n_action_steps 50 and --no-video, through runstage.bash (simulator lock, meter, disk reserve). report.py then writes
# diverse-report.json with the pre-registered comparisons (PROTOCOL.md).
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
exec 9>"$v/evaluation.lock"; flock -n 9
mapfile -t jobs < <(cd "$v" && python3 -B -c '
import arms
for arm in arms.ARMS:
    print(arm, arms.smoke(arm) or "-", arms.policy(arm))')
for job in "${jobs[@]}"; do
  read -r arm smoke policy <<<"$job"
  [[ "$smoke" == - ]] || jq -e '.passed==true' "$smoke" >/dev/null
  test -s "$policy/model.safetensors"
done
cd "$p"
for job in "${jobs[@]}"; do
  read -r arm smoke policy <<<"$job"
  label="eval-diverse-$arm-T4"
  if [[ -s "$v/test/$arm/T4/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task T4 --seeds-dir "$v/fresh-seeds" \
    --episodes 100 --policy-path "$policy" --output "$v/test/$arm" --n-action-steps 50 --no-video --device cuda:0
  test -s "$v/test/$arm/T4/episodes.json"
  jq -c --arg arm "$arm" '{arm:$arm,task:.task,successes:.successes,episodes:.episodes}' "$v/test/$arm/T4/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py"
