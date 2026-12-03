#!/usr/bin/env bash
# Round08-T10 phases B-D (TASK-390, Claude, delegated; pi*0.6 Algorithm 1 iteration k=2 for T10). After acquire.bash:
# corpus (CPU) -> copies -> Round06 features linked, SmolVLA image embeddings of the new episodes (GPU) -> critic refit on
# the whole corpus (CPU) -> labels with the Round06 horizon choice (Monte Carlo, n_step 100000; CPU) -> T10 specialist from
# B0 on all T10 data (GPU; B0's 2.12 passes over its eligible frames) -> canonical deploy -> CPU reload smoke -> CPU
# same-scene probe on the T10 scenes (diagnostic). Never evaluates a policy. Re-entrant; a failed step stops.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$e/round-04p-paper:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$c/training.lock"; flock -n 9
grep -q ' ACQUISITION_DONE' "$c/supervisor.log"
jq -e '.n_step==100000' "$e/round-06-repeat/n-choice.json" >/dev/null
if [[ ! -s "$c/corpus.json" ]]; then
  step BUILD_CORPUS
  py "$c/build_corpus.py" 2>&1 | tee "$c/build-corpus.log"
fi
jq -e '.production_complete==true' "$c/corpus.json" >/dev/null
cs="$(sha256sum "$c/corpus.json" | cut -d' ' -f1)"
step CORPUS "$cs" "$(jq -c .summary "$c/corpus.json")"
if [[ ! -s "$c/copies.json" ]]; then
  step MAKE_COPIES
  (cd "$c" && python3 -B make_copies.py "$cs")
fi
(cd "$c" && python3 -B make_copies.py "$cs" --check >/dev/null && python3 -B make_eval.py --check >/dev/null)
if [[ ! -e "$c/vla-features.done" ]]; then
  step LINK_FEATURES
  py "$c/link_features.py"
  step VLA_FEATURES
  "$e/runstage.bash" round08t10-vla-features train ./run_python.sh -B "$c/vla_features.py" --device cuda --batch 64
  [[ "$(find "$c/vla-features" -maxdepth 1 -regextype posix-extended -regex '.*/[0-9a-f]{32}\.npz' | wc -l)" == "$(jq '.episodes|length' "$c/corpus.json")" ]]
  touch "$c/vla-features.done"
fi
if [[ ! -s "$c/value/value-report.json" ]]; then
  step VALUE_FIT
  py "$c/value_fit.py" fit 2>&1 | tee "$c/value-fit.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$c/value/value-report.json" >/dev/null; then
  step VALUE_GATE_FAILED "$(jq -c .checks "$c/value/value-report.json")"; exit 10
fi
if [[ ! -s "$c/labels/value-report.json" ]]; then
  step LABELS "n_step=100000"
  py "$c/test_smooth_labels.py"
  py "$c/smooth_labels.py" --n-step 100000 2>&1 | tee "$c/labels.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64 and .n_step==100000' "$c/labels/value-report.json" >/dev/null; then
  step LABEL_GATE_FAILED "$(jq -c .checks "$c/labels/value-report.json")"; exit 10
fi
step LABELS_READY "$(jq -c '{n:.n_step,shares:.positive_set_shares,sha:.labels_sha256}' "$c/labels/value-report.json")"
task=T10
if [[ ! -s "$c/actor-raw-$task/actor_run.json" ]]; then
  step TRAIN_SPECIALIST_$task
  "$e/runstage.bash" "round08t10-$task-actor" train ./run_python.sh -B "$c/actor_specialist.py" train --task "$task"
fi
if [[ ! -d "$c/actor-ready-$task" ]]; then
  step CANONICAL_DEPLOY_$task
  py "$e/code/canonical_deploy.py" --raw "$c/actor-raw-$task" --base "$e/round-06-spec/init/pretrained_model" --output "$c/actor-ready-$task"
fi
if [[ ! -s "$c/actor-ready-$task/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE_$task
  py "$e/code/smoke_deploy.py" --raw "$c/actor-raw-$task/deploy/pretrained_model" \
    --ready "$c/actor-ready-$task/deploy/pretrained_model" --base "$b0" \
    --episode "$e/round-04-acquisition/autonomous/train/$task/seed-4041" --frame 0 --output "$c/actor-ready-$task/cpu-smoke.json"
fi
jq -e '.passed==true' "$c/actor-ready-$task/cpu-smoke.json" >/dev/null
out="$e/diagnostics/repeat-probe-round08t10.json"
if [[ ! -s "$out" ]]; then
  step REPEAT_PROBE
  nice -n 10 ./run_python.sh -B "$e/code/probe_repeats.py" --policy "$c/actor-ready-$task/deploy/pretrained_model" --b0 "$b0" \
    --corpus "$e/round-06-repeat/corpus.json" --tasks "$task" --output "$out" --k 8 >"$e/logs/repeat-probe-round08t10.log" 2>&1 \
    || step REPEAT_PROBE_FAILED_NOT_GATING
fi
step ROUND08T10_CANDIDATE_READY "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/actor-raw-$task/actor_run.json")"
