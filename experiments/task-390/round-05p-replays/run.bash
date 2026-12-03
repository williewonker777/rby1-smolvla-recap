#!/usr/bin/env bash
# Explicit metered repair lane only: no automatic waiting, training or evaluation.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
e="$(dirname "$here")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$here:$e/round-04p-paper:$e/round-04-evaluation:$e/round-04-training:$e/round-05p-acquisition:$e/next-round/code:$e/followup/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
py() { ./run_python.sh -B "$here/repair.py" "$@"; }
if [[ "${1:-}" == --check-inputs && $# == 1 ]]; then py check-inputs; exit; fi
if [[ "${1:-}" == --check-only && $# == 1 ]]; then py check; exit; fi
[[ $# == 0 ]]
test -s "$e/round-05p-acquisition/full-train-cohort.json"
exec 9>"$here/repairs.lock"; flock -n 9
[[ -s "$here/replay-scope.json" ]] || py register
py verify
# Capture the command's status explicitly: process substitution could swallow a
# failed registration check and accidentally finalize an empty list.
pending="$(py pending)"
while read -r task seed; do
  [[ -n "$task" ]] || continue
  py run --task "$task" --seed "$seed"
done <<< "$pending"
py finalize
