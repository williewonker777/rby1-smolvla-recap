#!/usr/bin/env bash
# Round13b-T4 acquisition (TASK-390, Claude, delegated, 2026-12-02; pi*0.6 Algorithm 1, the first on-policy iteration for
# T4, with correction recipe v2 from t4-repair/). It starts only after the user-requested twin ablation chain ends
# (TWINS_DONE or TWINS_STOPPED in ablation-twins/supervisor.log), so the twin runs use the GPUs first.
#  1. B0 on T4 TRAIN scenes 4000-4039, repeat 0 (round-06-repeat/collect_repeats.py unchanged), then one v2 correction per
#     failure (t4-repair/repair_t4.py: takeover at the policy's own early release, continue the pull, no re-grasp).
#  2. Gate (fixed before any v2 correction ran): if the trigger fired on at least 4 repeat-0 failures and fewer than half
#     of those corrections were verified (success_original after the takeover), stop with T4_RECIPE_FAILED and no training.
#  3. Repeat 1 and its corrections.
# Every simulator stage goes through runstage.bash (serial GPU-0 lock, meter, 18 GB disk reserve).
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/acquisition.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "ACQ_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (TWINS_DONE|TWINS_STOPPED)' "$e/ablation-twins/supervisor.log" 2>/dev/null; do sleep 60; done
step ACQ_START "$(grep -oE ' (TWINS_DONE|TWINS_STOPPED)' "$e/ablation-twins/supervisor.log" | tail -1)"
(cd "$e/t4-repair" && python3 -B make_collector.py --check >/dev/null && python3 -B make_driver.py --check >/dev/null)
SEEDS=($(seq 4000 4039))
cd "$p"
for r in 0 1; do
  complete() { find "$c/autonomous/r$r/train/T4" -name manifest.json -path "*/seed-*" 2>/dev/null | grep -v '\.pending/' | wc -l; }
  for attempt in 1 2 3; do
    (( $(complete) == ${#SEEDS[@]} )) && break
    step COLLECT T4 "r$r" "attempt=$attempt" "complete=$(complete)"
    if "$e/runstage.bash" "round13bt4-collect-T4-r$r-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" --policy-path "$b0" \
         --task T4 --output "$c/autonomous" --seeds "${SEEDS[@]}" --repeats "$r" --device cuda:0 --n-action-steps 50; then
      continue
    fi
    step COLLECT_ATTEMPT_FAILED T4 "r$r" "attempt=$attempt"
    while IFS= read -r pend; do
      dest="$c/interrupted/$(date +%Y%m%dT%H%M%S)/$(realpath --relative-to="$c/autonomous" "$pend")"
      mkdir -p "$(dirname "$dest")"; mv "$pend" "$dest"; step MOVED_INTERRUPTED "$dest"
    done < <(find "$c/autonomous" -type d -name 'seed-*.pending' -path "*/train/T4/*")
  done
  n="$(complete)"; (( n == ${#SEEDS[@]} )) || { step COLLECT_INCOMPLETE T4 "r$r" "$n"; exit 6; }
  wins="$(cat "$c"/autonomous/r$r/train/T4/seed-*/manifest.json | jq -s 'map(select(.success_original==true))|length')"
  step COLLECTED T4 "r$r" "episodes=$n successes=$wins"
  for seed in "${SEEDS[@]}"; do
    par="$c/autonomous/r$r/train/T4/seed-$seed"
    jq -e '.success_original==false' "$par/manifest.json" >/dev/null || continue
    out="$c/repairs/r$r/train/T4/seed-$seed"
    [[ -s "$out/manifest.json" ]] && continue
    if "$e/runstage.bash" "repair-round13bt4-T4-$seed-r$r" sim ./run_python.sh -B "$e/t4-repair/repair_t4.py" \
         --task T4 --parent "$par" --output "$c/repairs/r$r"; then
      step REPAIRED T4 "$seed" "r$r" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions,rule:.failure_proof.rule,notes:.recovery_witnesses.t4_v2}' "$out/manifest.json")"
    else
      step REPAIR_FAILED T4 "$seed" "r$r"
    fi
  done
  if ((r == 0)); then
    read -r fired verified < <(cat "$c"/repairs/r0/train/T4/seed-*/manifest.json 2>/dev/null \
      | jq -rs '[map(select(.prefix_actions!=null))|length, map(select(.correction_verified==true))|length]|@tsv')
    step T4_GATE "fired=${fired:-0} verified=${verified:-0}"
    if (( ${fired:-0} >= 4 && 2 * ${verified:-0} < ${fired:-0} )); then step T4_RECIPE_FAILED; exit 8; fi
  fi
done
step ACQUISITION_DONE "$(find "$c/autonomous" -name manifest.json -path '*/train/*' | wc -l) rollouts, $(find "$c/repairs" -name manifest.json -path '*/train/*' 2>/dev/null | wc -l) corrections"
