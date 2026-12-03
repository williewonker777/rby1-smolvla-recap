#!/usr/bin/env bash
# Round04r = Round04q with Monte Carlo advantages (copy of round-04q-smooth/run.bash; names change).
# Round04q text: Round04q = Round04p with cleaned labels only (smooth_labels.py: Round04p critic values averaged over
# 25 frames, exact zero advantages, zero floor; CPU) -> 60,000-step RECAP actor from smolvla_base with the
# Round04p init and recipe (GPU) -> canonical deploy -> CPU reload smoke -> CPU indicator probe.
# A CPU indicator probe of the 20,000-step checkpoint runs beside the training (diagnostic, non-gating).
# Never evaluates a policy. Re-entrant: finished steps are skipped; a failed step stops the chain.
set -euo pipefail
t="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$t")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
init="$e/round-04p-paper/init"
witness="$e/round-04-acquisition/autonomous/train/T1/seed-4041"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$t:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$t/training.lock"; flock -n 9
jq -e '.tensors_equal_to_base==500' "$init/init-check.json" >/dev/null
(cd "$t" && python3 -B make_copies.py --check >/dev/null)
if [[ ! -s "$t/labels/value-report.json" ]]; then
  step SMOOTH_LABELS
  py "$t/test_smooth_labels.py"
  py "$t/smooth_labels.py" 2>&1 | tee "$t/smooth-labels.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$t/labels/value-report.json" >/dev/null; then
  step LABEL_GATE_FAILED "$(jq -c .checks "$t/labels/value-report.json")"; exit 10
fi
step LABELS "$(jq -c '{sep:.autonomous_outcome.separation,run:.autonomous_median_run_frames,changed:.changed_vs_round04p.share,sha:.labels_sha256}' "$t/labels/value-report.json")"
if [[ ! -s "$t/actor-raw/actor_run.json" ]]; then
  probe20="$e/diagnostics/indicator-probe-round04r-20k.json"
  if [[ ! -s "$probe20" ]]; then
    bash "$t/probe_checkpoint.bash" 020000 "$probe20" >"$e/logs/indicator-probe-round04r-20k.log" 2>&1 &
  fi
  step TRAIN_ACTOR_60000
  "$e/runstage.bash" round04r-actor train ./run_python.sh -B "$t/actor_from_base.py" train --output "$t/actor-raw"
  wait || step INDICATOR_PROBE_20K_FAILED_NOT_GATING
fi
if [[ ! -d "$t/actor-ready" ]]; then
  step CANONICAL_DEPLOY
  py "$e/code/canonical_deploy.py" --raw "$t/actor-raw" --base "$init/pretrained_model" --output "$t/actor-ready"
fi
if [[ ! -s "$t/actor-ready/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE
  py "$e/code/smoke_deploy.py" --raw "$t/actor-raw/deploy/pretrained_model" \
    --ready "$t/actor-ready/deploy/pretrained_model" --base "$b0" --episode "$witness" --frame 0 \
    --output "$t/actor-ready/cpu-smoke.json"
fi
jq -e '.passed==true' "$t/actor-ready/cpu-smoke.json" >/dev/null
probe="$e/diagnostics/indicator-probe-round04r.json"
if [[ ! -s "$probe" ]]; then
  step INDICATOR_PROBE
  mkdir -p "$e/diagnostics"
  if py "$e/code/probe_indicator.py" --policy "$t/actor-ready/deploy/pretrained_model" --b0 "$b0" \
       --corpus "$e/round-04-training/corpus.json" --labels "$t/labels/value-labels.npz" --per-group 12 \
       --output "$probe" >"$e/logs/indicator-probe-round04r.log" 2>&1; then
    step INDICATOR_PROBE_DONE "$(jq -c '.summary|map_values({pos_neg:.pos_neg.arm,noise:.noise_spread.arm,closer:.matching_condition_closer_share_arm})' "$probe")"
  else
    step INDICATOR_PROBE_FAILED_NOT_GATING
  fi
fi
step ROUND04R_CANDIDATE_READY "$t/actor-ready/deploy/pretrained_model"
