#!/usr/bin/env bash
# Non-gating CPU diagnostics on one Round06 actor checkpoint while training goes on (TASK-390, Claude):
# code/probe_repeats.py (same-scene t = 0 test: does positive point at the successful repeats?) and
# code/probe_indicator.py (positive/negative/plain on recorded frames). Waits for checkpoints/last to reach STEP
# (or a later checkpoint). Usage: probe_checkpoint.bash STEP   (exits 3 if the actor stage stops first)
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
want="${1:?checkpoint step, e.g. 020000}"; tag="$((10#$want / 1000))k"
ck="$c/actor-raw/checkpoints"; events="$e/logs/stage-events.log"
from=$(($(wc -l <"$events") + 1))
while [[ "$(readlink "$ck/last" 2>/dev/null || true)" != "$want" ]]; do
  if tail -n +"$from" "$events" | grep -qE "^(STOP|INCOMPLETE_ARTIFACT) round06-actor "; then echo "ACTOR_STOPPED_BEFORE_$want"; exit 3; fi
  last="$(readlink "$ck/last" 2>/dev/null || true)"
  if [[ -d "$ck/$want/pretrained_model" && -n "$last" && "$last" > "$want" ]]; then break; fi
  sleep 30
done
sleep 10
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
echo "PROBE_START $want $(date -Is)"
nice -n 10 ./run_python.sh -B "$e/code/probe_repeats.py" --policy "$ck/$want/pretrained_model" --b0 "$b0" \
  --corpus "$c/corpus.json" --output "$e/diagnostics/repeat-probe-round06-$tag.json" --k 8
nice -n 10 ./run_python.sh -B "$e/code/probe_indicator.py" --policy "$ck/$want/pretrained_model" --b0 "$b0" \
  --corpus "$c/corpus.json" --labels "$c/labels/value-labels.npz" --per-group 12 \
  --output "$e/diagnostics/indicator-probe-round06-$tag.json"
echo "PROBE_DONE $want $(date -Is)"
