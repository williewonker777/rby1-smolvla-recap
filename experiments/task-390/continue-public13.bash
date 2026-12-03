#!/usr/bin/env bash
# TASK-390 public-score chain for Round13 (Claude, delegated; fixed 2026-12-02 11:10 before any Round13 rollout): waits until
# the Round13 evaluation chain logs CONFIRMATION_PASSED, then scores the Round13 candidate on the public seeds
# (public-candidate/run.bash round-13-iter; criterion: > B0 296/500). Exits without sim use when Round13 ends without a pass.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/public13-supervisor.log"; }
exec 9>"$e/public13-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$e/round13eval-supervisor.log" 2>/dev/null; do sleep 60; done
grep -q ' CONFIRMATION_PASSED' "$e/round13eval-supervisor.log" || { step NO_CONFIRMED_CANDIDATE round-13-iter; exit 0; }
step PUBLIC_START round-13-iter
rc=0; bash "$e/public-candidate/run.bash" round-13-iter || rc=$?
if ((rc == 10)); then step PUBLIC_NOT_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$e/public-candidate/round-13-iter/public-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step PUBLIC_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$e/public-candidate/round-13-iter/public-report.json")"
