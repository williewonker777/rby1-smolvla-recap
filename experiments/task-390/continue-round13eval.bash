#!/usr/bin/env bash
# Round13-iter evaluation chain (TASK-390, Claude, delegated): waits for the Round13 training chain (ROUND13_TRAINED), then
# the development screen (9390-9393; candidate > R1 and >= B0) and, after a pass, the confirmation (9560-9579; superiority
# over B0) of B0 + Round13 T7/T10 + the T3/T9 of the latest iteration whose development screen passed.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-13-iter"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round13eval-supervisor.log"; }
exec 9>"$e/round13eval-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (ROUND13_TRAINED|CHAIN_STOPPED)' "$e/round13-supervisor.log" 2>/dev/null; do sleep 60; done
grep -q ' ROUND13_TRAINED' "$e/round13-supervisor.log"
(cd "$t" && python3 -B make_eval.py --check >/dev/null)
step DEVELOPMENT_SCREEN "target=$(cd "$t" && python3 -B -c 'import arms; print(arms.TARGET)')"
rc=0; bash "$t/eval.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"
step CONFIRMATION
rc=0; bash "$t/eval.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp,per_task}' "$t/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp,per_task}' "$t/confirmation-report.json")"
