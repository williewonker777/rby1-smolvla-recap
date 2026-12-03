#!/usr/bin/env bash
# No evaluation registration until actual fresh anchored actor evidence seals.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
t="$e/round-03-training"; v="$e/round-03-evaluation"
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$e/round03-eval-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED round03-evaluation rc=$rc line=$LINENO"; fi' EXIT
step AWAIT_ACTUAL_ROUND03_FULL_OPTIMIZER_AUDIT
while tmux has-session -t '=task390-round03-learning' 2>/dev/null; do sleep 70; done
if [[ ! -s "$t/actor-train-audit.json" ]]; then
  step NO_COMPLETE_TRAINED_CANDIDATE_NO_POLICY_TRIAL
  exit 3
fi
step CHECK_METERED_ACTOR_RELOADED_LINEAGE_AND_FRESH_SEED_CUSTODY
bash "$v/run.bash" --check-only
step START_IDENTICAL_UNASSISTED_DEVELOPMENT_THEN_ONLY_ELIGIBLE_TESTS
bash "$v/run.bash"
step INDEPENDENT_COMPLETE_POLICY_EVIDENCE_NO_PROMOTION_OR_OVERWRITE
