#!/usr/bin/env bash
# Round04b: plain-prompt RECAP specialist from B0 on the sealed Round04 corpus and labels (no new data),
# sampling 0.70/0.25/0.05 as in Rounds 1-3. Metered GPU training, then CPU reload check. No evaluation.
set -euo pipefail
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$d")"; t4="$e/round-04-training"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
witness="$e/round-04-acquisition/autonomous/train/T1/seed-4041"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$d:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$d/training.lock"; flock -n 9
jq -e '.viable==true and (.labels_sha256|length)==64' "$t4/value/value-report.json" >/dev/null
if [[ ! -s "$d/specialist-raw/actor_run.json" ]]; then
  step TRAIN_PLAIN_SPECIALIST_1500
  "$e/runstage.bash" round04b-plain-specialist train ./run_python.sh -B "$d/specialist_plain.py" \
    --base "$b0" --replay "$hist" --corpus "$t4/corpus.json" --labels "$t4/value/value-labels.npz" \
    --value-report "$t4/value/value-report.json" --output "$d/specialist-raw" \
    --steps 1500 --warmup 100 --lr 8e-6 --weights 0.70 0.25 0.05
fi
if [[ ! -s "$d/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE
  ./run_python.sh -B "$d/smoke_plain.py" --ready "$d/specialist-raw/deploy/pretrained_model" --base "$b0" \
    --episode "$witness" --frame 0 --output "$d/cpu-smoke.json"
fi
jq -e '.passed==true' "$d/cpu-smoke.json" >/dev/null
step ROUND04B_CANDIDATE_READY "$d/specialist-raw/deploy/pretrained_model"
