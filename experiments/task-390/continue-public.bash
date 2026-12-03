#!/usr/bin/env bash
# TASK-390 public-score chain (Claude, delegated; fixed 2026-12-02 00:35 before any RECAP public run): waits until the
# Round11 or the Round12 evaluation chain logs CONFIRMATION_PASSED, then scores that round's candidate on the public seeds
# (public-candidate/run.bash; criterion: > B0 296/500). Exits without sim use when both chains end without a pass.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/public-supervisor.log"; }
exec 9>"$e/public-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
ended() { grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$1" 2>/dev/null; }
round=
while [[ -z "$round" ]]; do
  if grep -q ' CONFIRMATION_PASSED' "$e/round11eval-supervisor.log" 2>/dev/null; then round=round-11-iter
  elif grep -q ' CONFIRMATION_PASSED' "$e/round12eval-supervisor.log" 2>/dev/null; then round=round-12-iter
  elif ended "$e/round11eval-supervisor.log" && ended "$e/round12eval-supervisor.log"; then step NO_CONFIRMED_CANDIDATE; exit 0
  else sleep 60; fi
done
step PUBLIC_START "$round"
rc=0; bash "$e/public-candidate/run.bash" "$round" || rc=$?
if ((rc == 10)); then step PUBLIC_NOT_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$e/public-candidate/$round/public-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step PUBLIC_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$e/public-candidate/$round/public-report.json")"
