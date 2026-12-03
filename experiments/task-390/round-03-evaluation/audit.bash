#!/usr/bin/env bash
# Read-only final same-goal evaluator: absence/failure exits 3, never a pass.
set -euo pipefail
r="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$r")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$r:$e/round-03-training:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
exec ./run_python.sh -B "$r/audit_completion.py"
