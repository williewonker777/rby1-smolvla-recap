#!/usr/bin/env bash
# Round06-N50 control (TASK-390, Claude): labels from the unchanged Round06 critic with the paper's post-training
# horizon N = 50 (CPU) -> 83,000-step RECAP actor from smolvla_base on GPU 1 (runstage_gpu1.bash) -> canonical
# deploy -> CPU reload smoke -> CPU probes (diagnostic). The actor starts only after the Round06 60K CPU probe has
# finished (host RAM). Never evaluates a policy. Re-entrant: finished steps are skipped; a failed step stops.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
init="$e/round-04p-paper/init"
witness="$e/round-04-acquisition/autonomous/train/T1/seed-4041"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$e/round-04p-paper:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$c/training.lock"; flock -n 9
jq -e '.tensors_equal_to_base==500' "$init/init-check.json" >/dev/null
(cd "$c" && python3 -B make_copies.py --check >/dev/null)
jq -e '.n_step==100000 and .viable==true' "$e/round-06-repeat/labels/value-report.json" >/dev/null  # Round06 itself is the MC arm
if [[ ! -s "$c/labels/value-report.json" ]]; then
  step LABELS_N50
  py "$c/test_smooth_labels.py"
  py "$c/smooth_labels.py" --n-step 50 2>&1 | tee "$c/labels.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64 and .n_step==50' "$c/labels/value-report.json" >/dev/null; then
  step LABEL_GATE_FAILED "$(jq -c .checks "$c/labels/value-report.json")"; exit 10
fi
step LABELS_READY "$(jq -c '{n:.n_step,sep:.autonomous_outcome.separation,run:.autonomous_median_run_frames,shares:.positive_set_shares,sha:.labels_sha256}' "$c/labels/value-report.json")"
if [[ ! -s "$c/actor-raw/actor_run.json" ]]; then
  step WAIT_ROUND06_60K_PROBE
  until grep -qE '^PROBE_DONE 060000|ACTOR_STOPPED|Traceback' "$e/logs/probe-round06-60k.log" 2>/dev/null; do sleep 30; done
  step TRAIN_ACTOR_GPU1_83000
  bash "$c/runstage_gpu1.bash" round06n50-actor ./run_python.sh -B "$c/actor_from_base.py" train --output "$c/actor-raw"
fi
if [[ ! -d "$c/actor-ready" ]]; then
  step CANONICAL_DEPLOY
  py "$e/code/canonical_deploy.py" --raw "$c/actor-raw" --base "$init/pretrained_model" --output "$c/actor-ready"
fi
if [[ ! -s "$c/actor-ready/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE
  py "$e/code/smoke_deploy.py" --raw "$c/actor-raw/deploy/pretrained_model" \
    --ready "$c/actor-ready/deploy/pretrained_model" --base "$b0" --episode "$witness" --frame 0 \
    --output "$c/actor-ready/cpu-smoke.json"
fi
jq -e '.passed==true' "$c/actor-ready/cpu-smoke.json" >/dev/null
for probe in indicator repeat; do
  out="$e/diagnostics/$probe-probe-round06n50.json"
  [[ -s "$out" ]] && continue
  step "${probe^^}_PROBE"
  if [[ "$probe" == indicator ]]; then
    py "$e/code/probe_indicator.py" --policy "$c/actor-ready/deploy/pretrained_model" --b0 "$b0" --corpus "$e/round-06-repeat/corpus.json" \
      --labels "$c/labels/value-labels.npz" --per-group 12 --output "$out" >"$e/logs/$probe-probe-round06n50.log" 2>&1 || step "${probe^^}_PROBE_FAILED_NOT_GATING"
  else
    py "$e/code/probe_repeats.py" --policy "$c/actor-ready/deploy/pretrained_model" --b0 "$b0" --corpus "$e/round-06-repeat/corpus.json" \
      --output "$out" --k 8 >"$e/logs/$probe-probe-round06n50.log" 2>&1 || step "${probe^^}_PROBE_FAILED_NOT_GATING"
  fi
done
step ROUND06N50_CANDIDATE_READY "$c/actor-ready/deploy/pretrained_model"
