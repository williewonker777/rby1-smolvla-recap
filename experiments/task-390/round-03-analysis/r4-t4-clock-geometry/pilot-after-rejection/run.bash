#!/usr/bin/env bash
# Explicit future pilot only. No wait loop, no alternative, no training.
set -euo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
e="$(realpath -e "$d/../../..")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"; cd "$p"
export PYTHONPATH="$d:$e/next-round/code:$e/followup/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ "${1:-}" == --check-inputs && $# == 1 ]]; then
  CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" check-inputs
  exit
fi
[[ $# == 0 ]]
exec 9>"$d/pilot.lock"; flock -n 9
[[ -s "$d/pilot-contract.json" ]] || CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" register
CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" verify
[[ ! -e "$d/trial-started.json" && ! -e "$d/repairs" ]]
"$e/runstage.bash" repair-r4-t4-4037-grid200-after-r5-rejection sim ./run_python.sh "$d/pilot.py" run \
  --parent "$e/round-03-acquisition/autonomous/train/T4/seed-4037" --output "$d/repairs"
CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" audit
