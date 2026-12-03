#!/usr/bin/env bash
# Confirmation for the best oracle+recovery variant (pre-declared rule: highest 9390-9393 total among
# b0cor 0.05 / b0cor20 0.20 / b0cor40 0.40; ties -> lower recovery share), against R1 and B0 on fresh
# seeds 9560-9579 x T1-T10 (600 trials), stock evaluator, then the paired task-stratified bootstrap.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
r1="$w/runs/recap-pair/R1/deploy/pretrained_model"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round04c-supervisor.log"; }
exec 9>"$c/confirm.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED confirm rc=$rc line=$LINENO"; fi' EXIT
while pgrep -f '[r]ound-04c-controls/sweep.bash' >/dev/null; do sleep 30; done
if [[ ! -s "$c/confirm-choice.json" ]]; then
  best=""; bestn=-1
  for arm in b0cor b0cor20 b0cor40; do
    n=$(jq -s 'map(.successes)|add' "$c"/development/$arm/T*/summary.json)
    [[ $(ls "$c"/development/$arm/T*/summary.json | wc -l) == 10 ]] || { step "INCOMPLETE_DEV $arm"; exit 3; }
    if (( n > bestn )); then best=$arm; bestn=$n; fi
  done
  jq -n --arg arm "$best" --argjson n "$bestn" \
    --argjson all "$(for a in b0cor b0cor20 b0cor40; do jq -s --arg a $a '{($a): (map(.successes)|add)}' "$c"/development/$a/T*/summary.json; done | jq -s add)" \
    '{kind:"round04c-confirmation-choice-v1", rule:"highest 9390-9393 total; ties -> lower recovery share", chosen:$arm, chosen_total:$n, dev_totals:$all, reference_on_same_seeds:{B0:23,R1:17,R7:14,b0ft:24}}' > "$c/confirm-choice.json"
fi
arm_dir="$(jq -r .chosen "$c/confirm-choice.json")"; cand="$c/$arm_dir-raw/deploy/pretrained_model"
step "CONFIRMATION_START $(jq -c '{chosen,chosen_total,dev_totals}' "$c/confirm-choice.json")"
cd "$p"
for arm in candidate R1 B0; do
  case "$arm" in candidate) pol="$cand";; R1) pol="$r1";; B0) pol="$b0";; esac
  for i in 1 2 3 4 5 6 7 8 9 10; do
    task="T$i"; label="eval-round4c-confirmation-$arm-$task"
    if [[ -s "$c/confirmation/$arm/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
    "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
      --seeds-dir "$c/confirmation-seeds" --episodes 20 --policy-path "$pol" --output "$c/confirmation/$arm" \
      --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
    jq -c --arg a "$arm" '{arm:$a,task:.task,successes:.successes,episodes:.episodes}' "$c/confirmation/$arm/$task/summary.json"
  done
done
rc=0; python3 "$c/report.py" confirmation || rc=$?
step "CONFIRMATION_DONE rc=$rc $(jq -c '{totals,vs_R1_pp,vs_B0_pp,criterion_passed}' "$c/confirmation-report.json")"
