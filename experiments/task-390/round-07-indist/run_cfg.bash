#!/usr/bin/env bash
# Round07 in-distribution check, CFG beta=2 arm (TASK-390, Claude, delegated diagnostic; never a selection input).
# The same TRAIN scenes 4040-4049 x repeats 0,1 (Round06 noise seeds) with the specialists deployed with classifier-free
# guidance beta=2 (make_cfg_specialists.py, smoke-checked), T3 then T10. Starts after run.bash has ended; every
# simulator stage goes through runstage.bash.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
v="$c/cfg2"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/run-cfg.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CFG_STOPPED rc=$rc line=$LINENO"; fi' EXIT
SEEDS=(4040 4041 4042 4043 4044 4045 4046 4047 4048 4049); REPEATS=(0 1)
until grep -qE ' (INDIST_DONE|STOPPED rc=)' "$c/supervisor.log"; do sleep 60; done
step CFG_START
cd "$p"
complete() { find "$v/autonomous" -path "*/train/$1/seed-*" -name manifest.json 2>/dev/null | grep -v '\.pending/' | wc -l; }
for task in T3 T10; do
  jq -e '.passed==true' "$v/$task/cfg-smoke.json" >/dev/null
  for attempt in 1 2 3; do
    (( $(complete "$task") == ${#SEEDS[@]} * ${#REPEATS[@]} )) && break
    step CFG_COLLECT "$task" "attempt=$attempt" "complete=$(complete "$task")"
    if "$e/runstage.bash" "round07cfg2-indist-$task-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" \
         --policy-path "$v/$task/deploy/pretrained_model" --task "$task" --output "$v/autonomous" \
         --seeds "${SEEDS[@]}" --repeats "${REPEATS[@]}" --device cuda:0 --n-action-steps 50; then
      continue
    fi
    step CFG_COLLECT_ATTEMPT_FAILED "$task" "attempt=$attempt"
    while IFS= read -r pend; do
      dest="$v/interrupted/$(date +%Y%m%dT%H%M%S)/$(realpath --relative-to="$v/autonomous" "$pend")"
      mkdir -p "$(dirname "$dest")"; mv "$pend" "$dest"; step CFG_MOVED_INTERRUPTED "$dest"
    done < <(find "$v/autonomous" -type d -name 'seed-*.pending' -path "*/train/$task/*")
  done
  n="$(complete "$task")"; (( n == ${#SEEDS[@]} * ${#REPEATS[@]} )) || { step CFG_COLLECT_INCOMPLETE "$task" "$n"; exit 6; }
  wins="$(cat "$v"/autonomous/r*/train/"$task"/seed-*/manifest.json | jq -s 'map(select(.success_original==true))|length')"
  step CFG_COLLECTED "$task" "episodes=$n successes=$wins"
done
python3 -B "$c/report_cfg.py" | tee -a "$c/supervisor.log"
step CFG_DONE
