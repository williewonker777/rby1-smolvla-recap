#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$s")"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"; r="$s/next-behavior"; d="$e/round-01";
exec 9>"$r/full.lock"; flock -n 9
source "$w/lab-env.bash"; cd "$p"; export OMP_NUM_THREADS=1 PYTHONPATH="$s/code:$e/code:$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
check() { CUDA_VISIBLE_DEVICES="" ./run_python.sh "$s/code/full_behavior_collection.py" "$@"; }
until [[ -s "$d/scientific-failure-screen.json" || -s "$d/scientific-failure-confirmation.json" ]]; do
 if [[ -s "$d/evaluation-pipeline-report.json" ]]; then echo "PROMOTION_PASSED_NO_MORE_COLLECTION"; exit 0; fi
 if ! tmux has-session -t '=task390-recap-round01' 2>/dev/null; then
  [[ -s "$d/scientific-failure-screen.json" || -s "$d/scientific-failure-confirmation.json" ]] && break
  echo "EVAL_STOPPED_WITHOUT_SCIENTIFIC_RESULT; no decision substituted"; exit 3
 fi
 sleep 45
done
[[ -s "$r/full-registration.json" ]] || check register
check verify
until ! tmux has-session -t '=task390-next-policy-pilot' 2>/dev/null; do sleep 10; done
for t in T4 T5 T6 T1 T2 T3 T7 T8 T9 T10; do
 o="$(jq -er .output "$r/full-registration.json")"; pol="$(jq -er .previous_specialist "$r/registration.json")"
 pending=()
 for seed in 4030 4031 4032 4033 4034; do
  casepath="$o/train/$t/seed-$seed"
  if [[ -s "$casepath/manifest.json" ]]; then continue; fi
  [[ ! -e "$casepath" && ! -e "$casepath.pending" ]]; pending+=("$seed")
 done
 if ((${#pending[@]})); then
   suffix="$(IFS=-; echo "${pending[*]}")"
   "$e/runstage.bash" "explorerecap-next-full-$t-$suffix" sim ./vla_lab/collect_recap_rollouts.sh --task "$t" --seeds "${pending[@]}" --split train --output "$o" --policy-path "$pol" --device cuda:0
 fi
 check audit "$t"
done
[[ -s "$r/full-train-cohort.json" ]] || check finalize
echo "BALANCED_RECAP_TRAIN_COLLECTION_COMPLETED $(date -Is)"
