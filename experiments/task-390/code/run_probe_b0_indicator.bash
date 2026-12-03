#!/usr/bin/env bash
# Control for the indicator probe: code/probe_indicator.py on B0 itself, which never saw advantage text
# (same frames as the Round04q 20k probe: same labels and seed). TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$w/lightwheel_rby1_transfer/vla_lab/scripts:$w/lightwheel_rby1_transfer/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
nice -n 10 ./run_python.sh -B "$e/code/probe_indicator.py" --policy "$b0" --b0 "$b0" \
  --corpus "$e/round-04-training/corpus.json" --labels "$e/round-04q-smooth/labels/value-labels.npz" --per-group 12 \
  --output "$e/diagnostics/indicator-probe-b0-control.json"
echo B0_INDICATOR_CONTROL_FINISHED
