#!/usr/bin/env bash
# Round13-iter fresh paired test (TASK-390, Claude, delegated, 2026-12-02 20:05 KST; fixed before any Round13 rollout).
# Same protocol as round-13b-t4/eval.bash: B0 and the Round13 specialist of each task run on the same 40 fresh seeds of
# that task (fresh-seeds/<task>.json, 9620-9659; never evaluated or trained on), with the stock evaluator, stock horizons,
# n_action_steps 50 and --no-video, through runstage.bash (simulator lock, meter, disk reserve). fresh_report.py then applies
# the per-task inclusion rule (specialist successes > B0 successes on the same seeds) and writes confirmation-report.json.
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
for task in T7 T10; do jq -e '.passed==true' "$v/actor-ready-$task/cpu-smoke.json" >/dev/null; done
exec 9>"$v/evaluation.lock"; flock -n 9
mapfile -t jobs < <(cd "$v" && python3 -B -c '
import arms
for task in arms.FRESH_TASKS:
    for arm in ("B0", "specialist"):
        print(task, arm, arms.policy(arm, task))')
cd "$p"
for job in "${jobs[@]}"; do
  read -r task arm policy <<<"$job"
  label="eval-round13-fresh-$arm-$task"
  if [[ -s "$v/fresh/$arm/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" --seeds-dir "$v/fresh-seeds" \
    --episodes 40 --policy-path "$policy" --output "$v/fresh/$arm" --n-action-steps 50 --no-video --device cuda:0
  test -s "$v/fresh/$arm/$task/episodes.json"
  jq -c --arg arm "$arm" '{arm:$arm,task:.task,successes:.successes,episodes:.episodes}' "$v/fresh/$arm/$task/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/fresh_report.py"
