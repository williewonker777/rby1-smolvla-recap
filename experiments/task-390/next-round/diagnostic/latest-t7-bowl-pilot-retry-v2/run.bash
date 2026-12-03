#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
n="$(dirname "$(dirname "$d")")"; e="$(dirname "$n")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
exec > >(tee -a "$d/run.log") 2>&1
cd "$p"
source "$w/lab-env.bash"
export PYTHONPATH="$d:$n/code:$e/code:$p/vla_lab/scripts:$p/scripts" PYTHONDONTWRITEBYTECODE=1
parent="$e/followup/next-behavior/autonomous/train/T7/seed-4032"
[[ ! -e "$d/trial-started.json" && ! -e "$d/repairs" ]]
CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" verify
"$e/runstage.bash" repair-latest-t7-bowl-4032-retry-v2 sim ./run_python.sh "$d/pilot.py" run --parent "$parent" --output "$d/repairs"
CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" audit
jq '{kind,task,seed,cut,error,original_success,teacher_actions,actor_positive_eligible}' "$d/physical-audit.json"
