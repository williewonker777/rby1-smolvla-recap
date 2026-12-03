#!/usr/bin/env bash
# Round05p (second paper iteration, P2): capped cumulative corpus (C978 + the P1 TRAIN rollouts 4045-4049
# and their scripted repairs) -> seal -> reuse Round04p image embeddings and embed only new episodes (GPU)
# -> critic and labels (CPU; calibrators = the P1 rollouts) -> 60,000-step RECAP actor from smolvla_base
# (GPU) -> canonical deploy -> CPU reload smoke -> CPU indicator probe (diagnostic). Never evaluates a policy.
# Re-entrant: finished steps are skipped; a failed step stops the chain.
set -euo pipefail
t="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$t")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
witness="$e/round-05p-acquisition/autonomous/train/T1/seed-4045"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$t:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$t/training.lock"; flock -n 9
jq -e '.tensors_equal_to_base==500' "$e/round-04p-paper/init/init-check.json" >/dev/null
test -e "$e/round-04p-paper/vla-features.done"
if [[ ! -s "$t/corpus.json" ]]; then
  step BUILD_CAPPED_CORPUS
  py "$t/build_corpus.py" | tee "$t/corpus-summary.json"
fi
if [[ ! -s "$t/corpus-seal.json" ]]; then
  jq -n --arg c "$t/corpus.json" --arg s "$(sha256sum "$t/corpus.json" | cut -d' ' -f1)" \
    '{kind:"round05p-corpus-seal-v1",corpus:$c,sha256:$s}' >"$t/corpus-seal.json.tmp"
  mv -n "$t/corpus-seal.json.tmp" "$t/corpus-seal.json"
fi
[[ "$(jq -r .sha256 "$t/corpus-seal.json")" == "$(sha256sum "$t/corpus.json" | cut -d' ' -f1)" ]]
n="$(jq '.episodes|length' "$t/corpus.json")"
if [[ ! -e "$t/vla-features.done" ]]; then
  step LINK_ROUND04P_FEATURES
  py "$t/link_cache.py" | tee "$t/link-cache.json"
  step VLA_FEATURES_NEW_EPISODES
  "$e/runstage.bash" round05p-vla-features train ./run_python.sh -B "$t/vla_features.py" --device cuda --batch 64
  [[ "$(find "$t/vla-features" -maxdepth 1 -regextype posix-extended -regex '.*/[0-9a-f]{32}\.npz' | wc -l)" == "$n" ]]
  touch "$t/vla-features.done"
fi
if [[ ! -s "$t/value/value-report.json" ]]; then
  step VALUE_FIT
  py "$t/value_fit.py" fit 2>&1 | tee "$t/value-fit.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$t/value/value-report.json" >/dev/null; then
  step VALUE_GATE_FAILED "$(jq -c .checks "$t/value/value-report.json")"; exit 10
fi
if [[ ! -s "$t/actor-raw/actor_run.json" ]]; then
  step TRAIN_ACTOR_60000
  "$e/runstage.bash" round05p-actor train ./run_python.sh -B "$t/actor_from_base.py" train --output "$t/actor-raw"
fi
if [[ ! -d "$t/actor-ready" ]]; then
  step CANONICAL_DEPLOY
  py "$e/code/canonical_deploy.py" --raw "$t/actor-raw" --base "$e/round-04p-paper/init/pretrained_model" --output "$t/actor-ready"
fi
if [[ ! -s "$t/actor-ready/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE
  py "$e/code/smoke_deploy.py" --raw "$t/actor-raw/deploy/pretrained_model" \
    --ready "$t/actor-ready/deploy/pretrained_model" --base "$b0" --episode "$witness" --frame 0 \
    --output "$t/actor-ready/cpu-smoke.json"
fi
jq -e '.passed==true' "$t/actor-ready/cpu-smoke.json" >/dev/null
# Non-gating CPU diagnostic (code/probe_indicator.py): does the actor use its advantage text?
probe="$e/diagnostics/indicator-probe-round05p.json"
if [[ ! -s "$probe" ]]; then
  step INDICATOR_PROBE
  mkdir -p "$e/diagnostics"
  if py "$e/code/probe_indicator.py" --policy "$t/actor-ready/deploy/pretrained_model" --b0 "$b0" \
       --corpus "$t/corpus.json" --labels "$t/value/value-labels.npz" --per-group 12 \
       --output "$probe" >"$e/logs/indicator-probe-round05p.log" 2>&1; then
    step INDICATOR_PROBE_DONE "$(jq -c '.summary|map_values({pos_neg:.pos_neg.arm,noise:.noise_spread.arm,closer:.matching_condition_closer_share_arm})' "$probe")"
  else
    step INDICATOR_PROBE_FAILED_NOT_GATING
  fi
fi
step ROUND05P_CANDIDATE_READY "$t/actor-ready/deploy/pretrained_model"
