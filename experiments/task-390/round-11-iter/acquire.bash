#!/usr/bin/env bash
# Round11-iter acquisition (TASK-390, Claude, delegated; pi*0.6 Algorithm 1, next iteration for T7 and T10 with the
# Round09 VLM specialists as behavior policies; cap raised again under the user's earlier "상한 올려도 돼").
# Waits until the Round10-vlm chain has ended (shared simulator lock). For T7 then T10:
#  1. the Round09 VLM specialist (stock positive deploy) on TRAIN scenes 4000-4039, one rollout each (T7 repeat 0; T10
#     repeat 2, since the T10 repeats 0 and 1 of these scenes belong to Round08), collect_repeats.py unchanged, at most 3
#     Isaac attempts;
#  2. one scripted correction (repair_iter.py: frozen task recipe, parent = that specialist) for every failed rollout.
# Every simulator stage goes through runstage.bash (serial GPU-0 lock, meter, disk reserve).
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/acquisition.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "ACQ_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$e/round10vlm-supervisor.log" 2>/dev/null; do sleep 60; done
step ACQ_START
(cd "$c" && python3 -B make_repair.py --check >/dev/null)
SEEDS=($(seq 4000 4039))
declare -A REP=([T7]=0 [T10]=2)
cd "$p"
for task in T7 T10; do
  spec="$e/round-09-vlm/actor-ready-$task/deploy/pretrained_model"; r="${REP[$task]}"
  jq -e '.passed==true' "$e/round-09-vlm/actor-ready-$task/cpu-smoke.json" >/dev/null
  complete() { find "$c/autonomous/r$r/train/$task" -name manifest.json -path "*/seed-*" 2>/dev/null | grep -v '\.pending/' | wc -l; }
  for attempt in 1 2 3; do
    (( $(complete) == ${#SEEDS[@]} )) && break
    step COLLECT "$task" "attempt=$attempt" "complete=$(complete)"
    if "$e/runstage.bash" "round11-collect-$task-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" --policy-path "$spec" \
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
    if "$e/runstage.bash" "repair-round11-$task-$seed-r$r" sim ./run_python.sh -B "$c/repair_iter.py" \
         --task "$task" --parent "$par" --output "$c/repairs/r$r"; then
      step REPAIRED "$task" "$seed" "r$r" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions}' "$out/manifest.json")"
    else
      step REPAIR_FAILED "$task" "$seed" "r$r"
    fi
  done
done
step ACQUISITION_DONE "$(find "$c/autonomous" -name manifest.json -path '*/train/*' | wc -l) rollouts, $(find "$c/repairs" -name manifest.json -path '*/train/*' 2>/dev/null | wc -l) corrections"
