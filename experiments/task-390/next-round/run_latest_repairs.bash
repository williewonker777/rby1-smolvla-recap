#!/usr/bin/env bash
set -euo pipefail
n="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$n")"; s="$e/followup"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
reg="$n/repair-registration.json"; c="$s/next-behavior/full-train-cohort.json"; prog="$n/code/round2_repair.py"
exec 9>"$n/latest-repair.lock"; flock -n 9
source "$w/lab-env.bash"; cd "$p"; export PYTHONPATH="$n/code:$s/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts" OMP_NUM_THREADS=1
audit() { CUDA_VISIBLE_DEVICES="" ./run_python.sh "$prog" "$@"; }
test -s "$c"
[[ -s "$reg" ]] || audit register
audit verify-registration
for t in T4 T5 T6 T1 T2 T3 T7 T8 T9 T10; do
 for sd in 4030 4031 4032 4033 4034; do
  if jq -e --arg t "$t" --argjson s "$sd" 'any(.decisions[]; .task==$t and .seed==$s and .run_teacher)' "$reg" >/dev/null; then
   f="$n/replay-audits/$t-$sd.json"
   if [[ ! -s "$f" ]];then
    if jq -e --arg t "$t" --argjson s "$sd" 'any(.decisions[]; .task==$t and .seed==$s and .use_registered_pilot)' "$reg" >/dev/null; then
     audit adopt-pilot
    else
     src="$(jq -er --arg t "$t" --argjson s "$sd" '.episodes[]|select(.task==$t and .seed==$s)|.episode_dir' "$c")"
     "$e/runstage.bash" "repair-r02-$t-$sd" sim ./run_python.sh "$prog" collect --task "$t" --seed "$sd" --parent "$src" --output "$n/repairs"
     audit audit --task "$t" --seed "$sd"
    fi
   fi
  fi
 done
done
[[ -s "$n/repair-index.json" ]] || audit finalize
jq -e '.complete and .valid_latest_behavior_rollouts==50 and .eligible_for_specialist and .corrected_successes>0' "$n/repair-index.json" >/dev/null
echo "ROUND2_ACTUAL_RECOVERY_COHORT_COMPLETE $(date -Is)"
