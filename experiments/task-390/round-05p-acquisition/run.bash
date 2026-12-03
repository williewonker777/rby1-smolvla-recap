#!/usr/bin/env bash
# Explicit acquisition only. Never starts training, correction, or evaluation.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
e="$(dirname "$here")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"
cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$here:$e/round-04p-paper:$e/round-04-evaluation:$e/round-04-training:$e/code/train-lib:$e/next-round/code:$e/code:$p/vla_lab/scripts:$p/scripts"
py() { ./run_python.sh -B "$here/acquire.py" "$@"; }
if [[ "${1:-}" == --check-inputs && $# == 1 ]]; then py check-inputs; exit; fi
if [[ "${1:-}" == --check-only && $# == 1 ]]; then py check; exit; fi
[[ $# == 0 ]]
exec 9>"$here/acquisition.lock"; flock -n 9
[[ -s "$here/registration.json" ]] || py register
py verify
for task in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do py run "$task"; done
py finalize
