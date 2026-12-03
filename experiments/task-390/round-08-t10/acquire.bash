#!/usr/bin/env bash
# Round08-T10 acquisition (TASK-390, Claude, delegated; pi*0.6 Algorithm 1 iteration k=2 for T10, cap raised again
# under the user's earlier "상한 올려도 돼"). Waits until the Round07-long diagnostic has ended (shared simulator lock).
#  1. The Round06-spec T10 specialist (stock positive deploy) on TRAIN scenes 4000-4039, repeats 0,1 with the Round06
#     noise-seed rule (collect_repeats.py, unchanged), one Isaac session per attempt (at most 3 attempts);
#  2. one scripted correction (repair_spec.py: frozen T10 fixture recipe, parent = the specialist) for the first failed
#     repeat (lowest repeat index) of every scene. A failed correction stage is recorded and skipped.
# The 20 specialist rollouts of the Round07 in-distribution check (scenes 4040-4049) are also iteration-2 data; they get
# no new corrections (those scenes already carry two Round06 corrections each). Every simulator stage goes through
# runstage.bash (serial GPU lock, 15,000 MiB meter, 18 GB disk reserve).
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
spec="$e/round-06-spec/actor-ready-T10/deploy/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/acquisition.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "ACQ_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (LONG_DONE|LONG_STOPPED)' "$e/round-07-long/supervisor.log" 2>/dev/null; do sleep 60; done
step ACQ_START
(cd "$c" && python3 -B make_repair.py --check >/dev/null)
jq -e '.passed==true' "$e/round-06-spec/actor-ready-T10/cpu-smoke.json" >/dev/null
SEEDS=($(seq 4000 4039)); REPEATS=(0 1); task=T10
cd "$p"
complete() { find "$c/autonomous" -path "*/train/$task/seed-*" -name manifest.json 2>/dev/null | grep -v '\.pending/' | wc -l; }
for attempt in 1 2 3; do
  (( $(complete) == ${#SEEDS[@]} * ${#REPEATS[@]} )) && break
  step COLLECT "$task" "attempt=$attempt" "complete=$(complete)"
  if "$e/runstage.bash" "round08-collect-$task-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" --policy-path "$spec" \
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
n="$(complete)"; (( n == ${#SEEDS[@]} * ${#REPEATS[@]} )) || { step COLLECT_INCOMPLETE "$task" "$n"; exit 6; }
wins="$(cat "$c"/autonomous/r*/train/"$task"/seed-*/manifest.json | jq -s 'map(select(.success_original==true))|length')"
step COLLECTED "$task" "episodes=$n successes=$wins"
for seed in "${SEEDS[@]}"; do
  for r in "${REPEATS[@]}"; do
    par="$c/autonomous/r$r/train/$task/seed-$seed"
    jq -e '.success_original==false' "$par/manifest.json" >/dev/null || continue
    out="$c/repairs/r$r/train/$task/seed-$seed"
    if [[ ! -s "$out/manifest.json" ]]; then
      if "$e/runstage.bash" "repair-round08-$task-$seed-r$r" sim ./run_python.sh -B "$c/repair_spec.py" \
           --task "$task" --parent "$par" --output "$c/repairs/r$r"; then
        step REPAIRED "$task" "$seed" "r$r" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions}' "$out/manifest.json")"
      else
        step REPAIR_FAILED "$task" "$seed" "r$r"
      fi
    fi
    break  # one correction per scene: the first failed repeat
  done
done
step ACQUISITION_DONE "$(find "$c/autonomous" -name manifest.json -path '*/train/*' | wc -l) rollouts, $(find "$c/repairs" -name manifest.json -path '*/train/*' 2>/dev/null | wc -l) corrections"
