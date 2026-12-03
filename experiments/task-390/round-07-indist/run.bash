#!/usr/bin/env bash
# Round07 in-distribution check (TASK-390, Claude, delegated diagnostic; never a selection or promotion input).
# Does a Round06-spec specialist (positive indicator, stock deploy) succeed more often than B0 on the very TRAIN
# scenes whose B0 repeats it was trained on (4040-4049)? Each specialist runs 10 scenes x repeats 0,1 with the
# Round06 noise seeds (collect_repeats.py, unchanged), so every episode pairs with B0's r0/r1 on the same scene and
# noise seed. Runs only after the Round06-spec chain has ended (it shares the simulator lock); every simulator
# stage goes through runstage.bash. The rollouts are complete TRAIN episodes and may serve a later iteration.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/run.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
SEEDS=(4040 4041 4042 4043 4044 4045 4046 4047 4048 4049); REPEATS=(0 1)
until grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$e/round06spec-supervisor.log"; do sleep 60; done
step START_AFTER_ROUND06SPEC
cd "$p"
complete() { find "$c/autonomous" -path "*/train/$1/seed-*" -name manifest.json 2>/dev/null | grep -v '\.pending/' | wc -l; }
for task in T3 T7 T10; do
  spec="$e/round-06-spec/actor-ready-$task/deploy/pretrained_model"
  jq -e '.passed==true' "$e/round-06-spec/actor-ready-$task/cpu-smoke.json" >/dev/null
  for attempt in 1 2 3; do
    (( $(complete "$task") == ${#SEEDS[@]} * ${#REPEATS[@]} )) && break
    step COLLECT "$task" "attempt=$attempt" "complete=$(complete "$task")"
    if "$e/runstage.bash" "round07-indist-$task-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" --policy-path "$spec" \
         --task "$task" --output "$c/autonomous" --seeds "${SEEDS[@]}" --repeats "${REPEATS[@]}" \
         --device cuda:0 --n-action-steps 50; then
      continue
    fi
    step COLLECT_ATTEMPT_FAILED "$task" "attempt=$attempt"
    while IFS= read -r pend; do
      dest="$c/interrupted/$(date +%Y%m%dT%H%M%S)/$(realpath --relative-to="$c/autonomous" "$pend")"
      mkdir -p "$(dirname "$dest")"; mv "$pend" "$dest"; step MOVED_INTERRUPTED "$dest"
    done < <(find "$c/autonomous" -type d -name 'seed-*.pending' -path "*/train/$task/*")
  done
  n="$(complete "$task")"; (( n == ${#SEEDS[@]} * ${#REPEATS[@]} )) || { step COLLECT_INCOMPLETE "$task" "$n"; exit 6; }
  wins="$(cat "$c"/autonomous/r*/train/"$task"/seed-*/manifest.json | jq -s 'map(select(.success_original==true))|length')"
  step COLLECTED "$task" "episodes=$n successes=$wins"
done
python3 -B "$c/report.py" | tee -a "$c/supervisor.log"
step INDIST_DONE
