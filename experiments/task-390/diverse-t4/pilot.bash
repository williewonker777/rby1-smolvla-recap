#!/usr/bin/env bash
# Diverse-T4 pilot (TASK-390, Claude, 2026-12-03): the speed-diverse collector on TRAIN scenes 4000-4001, all six speeds,
# into pilot/ (never used for training or evaluation). Checks that every speed runs in the simulator and shows the
# speed -> success/length relation before the full collection. Through runstage.bash (simulator lock, meter, disk reserve).
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
(cd "$c" && python3 -B make_collector.py --check >/dev/null && python3 -B -I test_timewarp.py >/dev/null)
step PILOT_START
"$e/runstage.bash" diverse-pilot-T4 sim bash "$c/collect_diverse.sh" --policy-path "$b0" --task T4 --output "$c/pilot" \
  --seeds 4000 4001 --repeats 10 11 12 13 14 15 --device cuda:0 --n-action-steps 50
step PILOT_DONE "$(cat "$c"/pilot/r*/train/T4/seed-*/manifest.json | jq -sc 'map({seed,speed:.behavior_perturbation.speed,success:.success_original,steps:.executed_actions})')"
