#!/usr/bin/env bash
# Non-gating CPU diagnostic on the deployed Round06 candidate (83,000 steps): code/probe_repeats.py after the chain's
# indicator probe has finished. TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"; c="$e/round-06-repeat"
until [[ -s "$e/diagnostics/indicator-probe-round06.json" ]] || grep -q INDICATOR_PROBE_FAILED "$e/logs/round06-chain.log"; do sleep 20; done
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$w/lightwheel_rby1_transfer/vla_lab/scripts:$w/lightwheel_rby1_transfer/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nice -n 10 ./run_python.sh -B "$e/code/probe_repeats.py" --policy "$c/actor-ready/deploy/pretrained_model" \
  --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" --corpus "$c/corpus.json" \
  --output "$e/diagnostics/repeat-probe-round06-83k.json" --k 8
echo "PROBE_DONE 083000 $(date -Is)"
