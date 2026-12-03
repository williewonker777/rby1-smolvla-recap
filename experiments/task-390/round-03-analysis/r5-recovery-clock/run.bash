#!/usr/bin/env bash
set -euo pipefail
D="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
W=<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap
source "$W/lab-env.bash"
cd "$W/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/vla_lab/scripts:$PWD/scripts"
nice -n 10 ./run_python.sh -B "$D/probe.py" "$@"
