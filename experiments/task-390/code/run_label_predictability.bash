#!/usr/bin/env bash
# Runs code/label_predictability.py on the Round04q labels (CPU, nice). TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$e/round-04p-paper:$w/lightwheel_rby1_transfer/vla_lab/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
nice -n 10 ./run_python.sh -B "$e/code/label_predictability.py" --corpus "$e/round-04-training/corpus.json" \
  --labels "${1:-$e/round-04q-smooth/labels/value-labels.npz}" --features "$e/round-04p-paper/vla-features" \
  --output "${2:-$e/diagnostics/label-predictability-round04q.json}"
echo LABEL_PREDICTABILITY_FINISHED
