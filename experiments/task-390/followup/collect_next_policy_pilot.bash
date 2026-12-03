#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$s")"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"; r="$s/next-behavior"; m="$r/registration.json"
exec 9>"$r/pilot.lock"; flock -n 9
source "$w/lab-env.bash"; cd "$p"; export OMP_NUM_THREADS=1 PYTHONPATH="$s/code:$e/code:$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
check() { CUDA_VISIBLE_DEVICES="" ./run_python.sh "$s/code/next_behavior_collection.py" "$@"; }
check verify
for t in T4 T5 T6; do
 if [[ ! -s "$r/receipts/$t.json" ]];then
  a="$(jq -er --arg t "$t" '.authorized_pilot_only[$t][0]' "$m")"
  "$e/runstage.bash" "exploration-followup-$t-$a" sim ./vla_lab/collect_recap_rollouts.sh --task "$t" --seeds "$a" --split train --output "$(jq -er .output "$m")" --policy-path "$(jq -er .previous_specialist "$m")" --device cuda:0
  check audit "$t"
 fi
done
echo "LATEST_POLICY_PILOTS_COMPLETE $(date -Is)"
