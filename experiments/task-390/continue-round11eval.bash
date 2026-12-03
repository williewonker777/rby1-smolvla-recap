#!/usr/bin/env bash
# Round11-iter evaluation chain (TASK-390, Claude, delegated): waits for the Round11 training chain (ROUND11_TRAINED), then
# the development screen (9390-9393; candidate > R1 and >= B0) and, after a pass, the confirmation (9560-9579; superiority
# over B0) of B0 + Round09-vlm T3 + Round11 T7/T10.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-11-iter"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round11eval-supervisor.log"; }
exec 9>"$e/round11eval-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (ROUND11_TRAINED|CHAIN_STOPPED)' "$e/round11-supervisor.log" 2>/dev/null; do sleep 60; done
grep -q ' ROUND11_TRAINED' "$e/round11-supervisor.log"
(cd "$t" && python3 -B make_eval.py --check >/dev/null)
step DEVELOPMENT_SCREEN
rc=0; bash "$t/eval.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"
step CONFIRMATION
rc=0; bash "$t/eval.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp,per_task}' "$t/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp,per_task}' "$t/confirmation-report.json")"
