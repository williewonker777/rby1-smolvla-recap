#!/usr/bin/env bash
# Non-gating CPU diagnostic (code/probe_cfg.py): where guidance weights beta 0/1/1.5/2/3 move one Round04q
# actor checkpoint's chunks on recorded TRAIN frames. Waits for the indicator probe of the same checkpoint
# (AFTER.json) so the two CPU probes do not overlap, then runs. TASK-390, Claude.
# Usage: cfg_probe_checkpoint.bash STEP AFTER.json OUTPUT.json [ROUND_DIR]   (default round-04q-smooth)
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"; q="$e/${4:-round-04q-smooth}"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
want="${1:?checkpoint step}"; after="${2:?indicator probe json}"; out="${3:?output json}"
ck="$q/actor-raw/checkpoints/$want/pretrained_model"
until [[ -s "$after" ]]; do sleep 20; done
test -d "$ck"
work="$(mktemp -d "$c/.cfg-probe-work-$want-XXXXXX")"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "CFG_PROBE_START $want $(date -Is)"
nice -n 10 ./run_python.sh -B "$e/code/probe_cfg.py" --policy "$ck" \
  --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" \
  --corpus "$e/round-04-training/corpus.json" --labels "$q/labels/value-labels.npz" --per-group 12 \
  --work "$work/dirs" --output "$out"
rm -rf "$work"
echo "CFG_PROBE_FINISHED $want $(date -Is)"
