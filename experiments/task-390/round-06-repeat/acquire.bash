#!/usr/bin/env bash
# Round06 phase A (TASK-390, Claude; user-approved option (b), cap raised). For T3, T7, T10 in turn:
#  1. B0 rollouts on TRAIN scenes 4040-4049, 6 repeats each with separate policy noise (collect_repeats.py),
#     one Isaac session per attempt; an interrupted .pending episode is moved to interrupted/ (never a
#     dataset) and the remaining episodes are collected again (at most 3 attempts per task);
#  2. one scripted correction (repair_repeats.py, frozen task recipe) for each of the first two failed
#     repeats (lowest repeat index) of every scene. A failed correction stage is recorded and skipped.
# Every simulator stage goes through runstage.bash (serial GPU lock, 15,000 MiB meter, 18 GB disk reserve).
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round06-supervisor.log"; }
exec 9>"$c/acquisition.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
SEEDS=(4040 4041 4042 4043 4044 4045 4046 4047 4048 4049); REPEATS=(0 1 2 3 4 5)
cd "$p"
complete() { find "$c/autonomous" -path "*/train/$1/seed-*" -name manifest.json 2>/dev/null | grep -v '\.pending/' | wc -l; }
for task in T3 T7 T10; do
  for attempt in 1 2 3; do
    (( $(complete "$task") == ${#SEEDS[@]} * ${#REPEATS[@]} )) && break
    step COLLECT "$task" "attempt=$attempt" "complete=$(complete "$task")"
    if "$e/runstage.bash" "round06-collect-$task-a$attempt" sim bash "$c/collect_repeats.sh" --policy-path "$b0" \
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
  for seed in "${SEEDS[@]}"; do
    k=0
    for r in "${REPEATS[@]}"; do
      par="$c/autonomous/r$r/train/$task/seed-$seed"
      jq -e '.success_original==false' "$par/manifest.json" >/dev/null || continue
      ((k < 2)) || break
      k=$((k + 1))
      out="$c/repairs/r$r/train/$task/seed-$seed"
      [[ -s "$out/manifest.json" ]] && continue
      if "$e/runstage.bash" "repair-round06-$task-$seed-r$r" sim ./run_python.sh -B "$c/repair_repeats.py" \
           --task "$task" --parent "$par" --output "$c/repairs/r$r"; then
        step REPAIRED "$task" "$seed" "r$r" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions}' "$out/manifest.json")"
      else
        step REPAIR_FAILED "$task" "$seed" "r$r"
      fi
    done
  done
done
step ACQUISITION_DONE "$(find "$c/autonomous" -name manifest.json -path '*/train/*' | wc -l) rollouts, $(find "$c/repairs" -name manifest.json -path '*/train/*' | wc -l) corrections"
