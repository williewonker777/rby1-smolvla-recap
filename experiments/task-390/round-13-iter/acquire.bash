#!/usr/bin/env bash
# Round13-iter acquisition (TASK-390, Claude, delegated; pi*0.6 Algorithm 1: T7 k=3 with correction recipe v2, T10 k=4).
# Revived 2026-12-02 20:05 KST (Claude; before any Round13 rollout): starts after the Round13b-T4 chain ended
# (T4_RECIPE_FAILED, FRESH_NOT_PASSED, PUBLIC_NOT_PASSED or PUBLIC_PASSED in round13bt4-supervisor.log, or T4_ABANDONED
# written there by hand); a crashed Round13b chain (CHAIN_STOPPED) is not an end and is resumed by hand first.
# 2026-12-02 22:30 (user: "후속 라운드 진행해", after the Round12 candidate passed the public 500 at 21:52): a Round13b public
# pass no longer stops this round. The loop goal is already met; the follow-up rounds now build the fresh-seed-validated
# candidate of combined_public.py. Original condition (stood down 14:21 when Round12 passed confirmation): after the Round12
# evaluation chain ended without a pass.
#  1. late v2 corrections of the Round11 T7 failures on which v2 fires (offline replay 2026-12-02; the four tested in
#     t7-repair-v2 are not repeated): parents = Round11 rollouts of the Round09 VLM T7 specialist;
#  2. T7: the Round11 T7 specialist on TRAIN scenes 4000-4039, repeat 1, then one v2 correction per failure (repair_t7.py);
#  3. T10: the Round11 T10 specialist on TRAIN scenes 4000-4039, repeat 3 (0/1 Round08, 2 Round11), then one frozen fixture
#     correction per failure (repair_iter.py).
# Every simulator stage goes through runstage.bash (serial GPU-0 lock, meter, disk reserve); collect_repeats.py unchanged.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/acquisition.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "ACQ_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (T4_RECIPE_FAILED|FRESH_NOT_PASSED|PUBLIC_NOT_PASSED|PUBLIC_PASSED|T4_ABANDONED)' "$e/round13bt4-supervisor.log" 2>/dev/null; do sleep 60; done
step ROUND13B_ENDED "$(grep -oE ' (T4_RECIPE_FAILED|FRESH_NOT_PASSED|PUBLIC_NOT_PASSED|PUBLIC_PASSED|T4_ABANDONED)' "$e/round13bt4-supervisor.log" | tail -1)"
# 2026-12-03 10:50 (user: "하나의 작업에 대해서 다양한 모션 동작으로 데이터를 쌓아서 확인해봐"): the diverse-motion T4 test
# (diverse-t4/) runs first; this round starts when it ended (DIVERSE_DONE, or DIVERSE_ABANDONED written there by hand).
until grep -qE ' (DIVERSE_DONE|DIVERSE_ABANDONED)' "$e/diverse-t4/supervisor.log" 2>/dev/null; do sleep 60; done
step DIVERSE_ENDED "$(grep -oE ' (DIVERSE_DONE|DIVERSE_ABANDONED)' "$e/diverse-t4/supervisor.log" | tail -1)"
step ACQ_START
(cd "$c" && python3 -B make_repair.py --check >/dev/null)
(cd "$e/t7-repair-v2" && python3 -B make_collector.py --check >/dev/null)
jq -e '.passed==true' "$e/round-11-iter/actor-ready-T7/cpu-smoke.json" >/dev/null
jq -e '.passed==true' "$e/round-11-iter/actor-ready-T10/cpu-smoke.json" >/dev/null
SEEDS=($(seq 4000 4039))
cd "$p"
# 1. late v2 corrections (fixed list: v2 fires offline, not among the four tested)
for seed in 4001 4005 4010 4011 4016 4017 4023 4027 4028 4030 4032 4036 4038; do
  par="$e/round-11-iter/autonomous/r0/train/T7/seed-$seed"; out="$c/late-repairs/r0/train/T7/seed-$seed"
  jq -e '.success_original==false' "$par/manifest.json" >/dev/null
  [[ -s "$out/manifest.json" ]] && continue
  if "$e/runstage.bash" "repair-round13late-T7-$seed-r0" sim ./run_python.sh -B "$c/repair_t7.py" --task T7 --parent "$par" --output "$c/late-repairs/r0"; then
    step LATE_REPAIRED T7 "$seed" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions,rule:.failure_proof.rule}' "$out/manifest.json")"
  else
    step LATE_REPAIR_FAILED T7 "$seed"
  fi
done
declare -A REP=([T7]=1 [T10]=3)
declare -A FIX=([T7]=repair_t7.py [T10]=repair_iter.py)
for task in T7 T10; do
  spec="$e/round-11-iter/actor-ready-$task/deploy/pretrained_model"; r="${REP[$task]}"
  complete() { find "$c/autonomous/r$r/train/$task" -name manifest.json -path "*/seed-*" 2>/dev/null | grep -v '\.pending/' | wc -l; }
  for attempt in 1 2 3; do
    (( $(complete) == ${#SEEDS[@]} )) && break
    step COLLECT "$task" "attempt=$attempt" "complete=$(complete)"
    if "$e/runstage.bash" "round13-collect-$task-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" --policy-path "$spec" \
         --task "$task" --output "$c/autonomous" --seeds "${SEEDS[@]}" --repeats "$r" --device cuda:0 --n-action-steps 50; then
      continue
    fi
    step COLLECT_ATTEMPT_FAILED "$task" "attempt=$attempt"
    while IFS= read -r pend; do
      dest="$c/interrupted/$(date +%Y%m%dT%H%M%S)/$(realpath --relative-to="$c/autonomous" "$pend")"
      mkdir -p "$(dirname "$dest")"; mv "$pend" "$dest"; step MOVED_INTERRUPTED "$dest"
    done < <(find "$c/autonomous" -type d -name 'seed-*.pending' -path "*/train/$task/*")
  done
  n="$(complete)"; (( n == ${#SEEDS[@]} )) || { step COLLECT_INCOMPLETE "$task" "$n"; exit 6; }
  wins="$(cat "$c"/autonomous/r$r/train/"$task"/seed-*/manifest.json | jq -s 'map(select(.success_original==true))|length')"
  step COLLECTED "$task" "episodes=$n successes=$wins"
  for seed in "${SEEDS[@]}"; do
    par="$c/autonomous/r$r/train/$task/seed-$seed"
    jq -e '.success_original==false' "$par/manifest.json" >/dev/null || continue
    out="$c/repairs/r$r/train/$task/seed-$seed"
    [[ -s "$out/manifest.json" ]] && continue
    if "$e/runstage.bash" "repair-round13-$task-$seed-r$r" sim ./run_python.sh -B "$c/${FIX[$task]}" \
         --task "$task" --parent "$par" --output "$c/repairs/r$r"; then
      step REPAIRED "$task" "$seed" "r$r" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions,rule:.failure_proof.rule}' "$out/manifest.json")"
    else
      step REPAIR_FAILED "$task" "$seed" "r$r"
    fi
  done
done
step ACQUISITION_DONE "$(find "$c/autonomous" -name manifest.json -path '*/train/*' | wc -l) rollouts, $(find "$c/repairs" "$c/late-repairs" -name manifest.json -path '*/train/*' 2>/dev/null | wc -l) corrections"
