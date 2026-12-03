#!/usr/bin/env bash
# Non-gating CPU diagnostic (code/probe_indicator.py) on one Round04r actor checkpoint while training goes
# on: waits for checkpoints/last to reach STEP (or a later checkpoint), then probes the advantage text.
# Usage: probe_checkpoint.bash STEP OUTPUT.json   (exits 3 if the actor stage stops before STEP)
set -euo pipefail
t="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$t")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
want="${1:?checkpoint step, e.g. 020000}"; out="${2:?output json}"
ck="$t/actor-raw/checkpoints"; events="$e/logs/stage-events.log"
from=$(($(wc -l <"$events") + 1))
while [[ "$(readlink "$ck/last" 2>/dev/null || true)" != "$want" ]]; do
  if tail -n +"$from" "$events" | grep -qE "^(STOP|INCOMPLETE_ARTIFACT) round04r-actor "; then echo "ACTOR_STOPPED_BEFORE_$want"; exit 3; fi
  last="$(readlink "$ck/last" 2>/dev/null || true)"
  if [[ -d "$ck/$want/pretrained_model" && -n "$last" && "$last" > "$want" ]]; then break; fi
  sleep 20
done
sleep 5
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "PROBE_START $want $(date -Is)"
nice -n 10 ./run_python.sh -B "$e/code/probe_indicator.py" --policy "$ck/$want/pretrained_model" \
  --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" \
  --corpus "$e/round-04-training/corpus.json" --labels "$t/labels/value-labels.npz" --per-group 12 --output "$out"
echo "PROBE_DONE $want $(date -Is)"
