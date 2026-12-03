#!/usr/bin/env bash
# Explicit production entry; no automatic retry/resume or actor training.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
e="$(dirname "$(dirname "$here")")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$here:$p/vla_lab/scripts:$p/scripts"
py() { ./run_python.sh -B "$here/cache_production.py" "$@"; }
if [[ "${1:-}" == --check-only && $# == 1 ]]; then py check; exit; fi
[[ $# == 0 ]]
exec 9>"$here/cache-production.lock"; flock -n 9
# A prior registration is intentionally not reused: inspect it explicitly.
py register
"$e/runstage.bash" cache-round03-b0-nominal-flow train ./run_python.sh -B "$here/cache_production.py" produce --output "$here/production"
py finalize
py verify
