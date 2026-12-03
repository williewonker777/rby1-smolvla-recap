#!/usr/bin/env bash
set -euo pipefail
n="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$n")"; s="$e/followup"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
(cd "$n"; sha256sum -c --quiet latest-pilot-source.sha256)
(cd "$p"; sha256sum -c --quiet "$n/latest-pilot-runtime-dependencies.sha256")
"$e/runstage.bash" repair-r3-pilot-T4-4030 sim ./run_python.sh "$n/code/iter_recap_latest_drawer_repair.py" --parent "$s/next-behavior/autonomous/train/T4/seed-4030" --output "$n/repairs"
source "$w/lab-env.bash"; cd "$p"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$n/code:$s/code:$e/code:$p/vla_lab/scripts:$p/scripts"
./run_python.sh "$n/code/latest_pilot_audit.py" audit
