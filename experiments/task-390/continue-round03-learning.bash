#!/usr/bin/env bash
# Wait for actual verified new physical training data; no official evaluator here.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
t="$e/round-03-training"; q="$e/round-03-repairs"
[[ $# == 0 || ( $# == 1 && "$1" == "--accepted-value-only" ) ]]
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$e/round03-learning-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED round03-learning rc=$rc line=$LINENO"; fi' EXIT
step AWAIT_COMPLETE_PHYSICAL_REPAIRS_AND_CORPUS
while tmux has-session -t '=task390-round03-physical' 2>/dev/null; do sleep 70; done
if [[ ! -s "$t/corpus.json" || ! -s "$q/repair-index.json" ]]; then
  step NO_PRODUCTION_CORPUS_NO_OPTIMIZER
  exit 3
fi
jq -e '.kind=="round03-audited-cumulative-train-corpus-v1" and .production_complete==true and .diagnostic_only==false and .capacity_verified.latest_parents==50 and .capacity_verified.latest_actor_positive_branches>0' "$t/corpus.json" >/dev/null
if [[ $# == 0 ]]; then
  step VERIFY_TRAIN_ONLY_AND_REFIT_PROJECTED_OOF_PRIMARY
  bash "$t/value/run.bash" check
  if [[ ! -s "$t/primary-value/fit-receipt.json" ]]; then
    bash "$t/value/run.bash" fit --execute
  fi
  bash "$t/value/run.bash" select --execute
else
  step EXPLICIT_HANDOFF_TO_REPRODUCED_VALUE_SELECTION_NO_FIT_RERUN
fi
bash "$t/run_anchored.bash" --adopt-value
step APPROVED_VALUE_THEN_METERED_FROZEN_B0_CACHE
if [[ ! -s "$t/retention/production/cache-index.json" ]]; then
  bash "$t/retention/cache_production.bash"
fi
step VERIFY_CACHE_AND_ACTUAL_16_STEP_OPTIMIZER_SMOKE_BEFORE_FINAL_MODEL
bash "$t/run_anchored.bash" --check-only
bash "$t/run_anchored.bash"
test -s "$t/actor-train-audit.json"
step TRAINED_UNEVALUATED_ROUND03_CANDIDATE_NO_PROMOTION
