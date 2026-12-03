#!/usr/bin/env bash
# code/probe_language.py on B0 and the Round04r 20,000-step actor (CPU, nice). TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$w/lightwheel_rby1_transfer/vla_lab/scripts:$w/lightwheel_rby1_transfer/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
work="$(mktemp -d "$e/code/.language-probe-XXXXXX")"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
nice -n 10 ./run_python.sh -B "$e/code/probe_language.py" --policy "B0=$b0" \
  --policy "R4r20k=$e/round-04r-mc/actor-raw/checkpoints/020000/pretrained_model:recap" \
  --b0 "$b0" --corpus "$e/round-04-training/corpus.json" --labels "$e/round-04r-mc/labels/value-labels.npz" \
  --per-group 8 --work "$work/dirs" --output "${1:-$e/diagnostics/language-probe-b0-round04r-20k.json}"
rm -rf "$work"
echo LANGUAGE_PROBE_FINISHED
