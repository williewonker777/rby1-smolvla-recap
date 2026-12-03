#!/usr/bin/env bash
# Round04: capped corpus -> CPU critic/labels -> metered GPU specialist -> canonical deploy -> CPU smoke.
# Never evaluates a policy. Re-entrant: finished steps are skipped, a failed step stops the chain.
set -euo pipefail
t="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$t")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
anchor="$e/anchor-ready/deploy/pretrained_model"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
witness="$e/round-04-acquisition/autonomous/train/T1/seed-4041"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$t:$e/next-round/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$t/training.lock"; flock -n 9
if [[ ! -s "$t/corpus.json" ]]; then
  step BUILD_CAPPED_CORPUS
  py "$t/build_corpus.py" | tee "$t/corpus-summary.json"
fi
if [[ ! -s "$t/value/value-report.json" ]]; then
  step VALUE_FEATURES
  py "$t/value_fit.py" features >"$t/value-features.log" 2>&1
  step VALUE_FIT
  py "$t/value_fit.py" fit 2>&1 | tee "$t/value-fit.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$t/value/value-report.json" >/dev/null; then
  step VALUE_GATE_FAILED; exit 10
fi
if [[ ! -s "$t/specialist-raw/actor_run.json" ]]; then
  step TRAIN_SPECIALIST_1500
  "$e/runstage.bash" round04-specialist train ./run_python.sh -B "$t/specialist.py" \
    --base "$anchor" --anchor-receipt "$e/anchor-ready/actor_run.json" --replay "$hist" \
    --corpus "$t/corpus.json" --labels "$t/value/value-labels.npz" --value-report "$t/value/value-report.json" \
    --output "$t/specialist-raw" --steps 1500 --warmup 100 --lr 8e-6
fi
test -s "$t/specialist-raw/round04-method.json"
if [[ ! -d "$t/specialist-ready" ]]; then
  step CANONICAL_DEPLOY
  py "$e/code/canonical_deploy.py" --raw "$t/specialist-raw" --base "$anchor" --output "$t/specialist-ready"
fi
if [[ ! -s "$t/specialist-ready/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE
  py "$e/code/smoke_deploy.py" --raw "$t/specialist-raw/deploy/pretrained_model" \
    --ready "$t/specialist-ready/deploy/pretrained_model" --base "$b0" --episode "$witness" --frame 0 \
    --output "$t/specialist-ready/cpu-smoke.json"
fi
jq -e '.passed==true' "$t/specialist-ready/cpu-smoke.json" >/dev/null
step ROUND04_CANDIDATE_READY "$t/specialist-ready/deploy/pretrained_model"
