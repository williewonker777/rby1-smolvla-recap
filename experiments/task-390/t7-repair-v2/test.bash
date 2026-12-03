#!/usr/bin/env bash
# T7 recipe v2 sim test (TASK-390, Claude, 2026-12-02): v2 corrections of four failed Round11 T7 TRAIN rollouts of the
# Round09 VLM T7 specialist, chosen before any v2 run for their drawer opening at action 420 (0.07, 0.08, 0.146, 0.203).
# Waits until the Round11 evaluation chain has ended (no GPU-1 training then; Isaac also holds about 3.5 GB of GPU 1). Each
# correction is one runstage.bash sim stage (simulator lock, meter, disk reserve), so it interleaves with Round12's
# acquisition stages. It never starts a stage once Round12's acquisition is done (its GPU-1 training may then start).
# Not a training input by itself; the result decides whether a later round uses recipe v2 for T7.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/test.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "V2_TEST_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$e/round11eval-supervisor.log" 2>/dev/null; do sleep 60; done
(cd "$c" && python3 -B make_collector.py --check >/dev/null && python3 -B make_driver.py --check >/dev/null)
step V2_TEST_START
cd "$p"
for seed in 4018 4013 4034 4006; do
  if grep -q ' ACQUISITION_DONE' "$e/round-12-iter/supervisor.log" 2>/dev/null; then step V2_TEST_SKIPPED_ROUND12_ACQUIRED "$seed"; continue; fi
  par="$e/round-11-iter/autonomous/r0/train/T7/seed-$seed"; out="$c/repairs/r0/train/T7/seed-$seed"
  [[ -s "$out/manifest.json" ]] && continue
  if "$e/runstage.bash" "repair-t7v2-T7-$seed-r0" sim ./run_python.sh -B "$c/repair_v2.py" --task T7 --parent "$par" --output "$c/repairs/r0"; then
    step V2_REPAIRED "$seed" "$(jq -c '{prefix_actions,success_original,correction_verified,executed_actions,rule:.failure_proof.rule}' "$out/manifest.json")"
  else
    step V2_REPAIR_FAILED "$seed"
  fi
done
n="$(find "$c/repairs" -name manifest.json | wc -l)"; v="$(cat "$c"/repairs/r0/train/T7/seed-*/manifest.json 2>/dev/null | jq -s 'map(select(.correction_verified==true))|length')"
step V2_TEST_DONE "children=$n verified=$v"
