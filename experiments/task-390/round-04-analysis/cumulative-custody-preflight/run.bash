#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
e="$(realpath -e "$d/../..")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")";p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash";cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$d:$e/next-round/code:$e/code:$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
nice -n 10 ./run_python.sh -B "$d/custody.py" "$@"
