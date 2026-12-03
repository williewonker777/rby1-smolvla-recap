#!/usr/bin/env bash
# Read-only evaluator for the same native task after Round01 scientific rejection.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"
cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$e/next-round/code:$e/followup/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
exec ./run_python.sh -B "$e/code/audit_native_goal.py" --round 2
