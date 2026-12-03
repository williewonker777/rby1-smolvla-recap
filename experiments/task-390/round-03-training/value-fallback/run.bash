#!/usr/bin/env bash
# CPU inference only; leader reviews this separate method before --execute.
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
t="$(dirname "$v")"; e="$(dirname "$t")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$v:$t/value:$t:$e/next-round/code:$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
exec ./run_python.sh -B "$v/fixed_equal.py" "$@"
