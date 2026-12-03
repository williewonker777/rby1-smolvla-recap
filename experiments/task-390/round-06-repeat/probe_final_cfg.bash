#!/usr/bin/env bash
# Non-gating CPU diagnostic on the deployed Round06 candidate: code/probe_cfg.py (beta 0/1/1.5/2/3). TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"; c="$e/round-06-repeat"
work="$(mktemp -d "$c/.cfg-probe-work-XXXXXX")"
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$w/lightwheel_rby1_transfer/vla_lab/scripts:$w/lightwheel_rby1_transfer/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nice -n 10 ./run_python.sh -B "$e/code/probe_cfg.py" --policy "$c/actor-raw/checkpoints/083000/pretrained_model" \
  --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" --corpus "$c/corpus.json" \
  --labels "$c/labels/value-labels.npz" --per-group 12 --work "$work/dirs" --output "$e/diagnostics/cfg-probe-round06-83k.json"
rm -rf "$work"
echo "CFG_PROBE_FINISHED $(date -Is)"
