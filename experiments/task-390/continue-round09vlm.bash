#!/usr/bin/env bash
# Round09-vlm chain (TASK-390, Claude, delegated): waits until the Round08-T10 chain has ended (shared simulator lock),
# then round-09-vlm/run.bash -> development screen (9390-9393; candidate > R1 and >= B0) -> after a pass, the confirmation
# (9560-9579; superiority over B0).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-09-vlm"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round09vlm-supervisor.log"; }
exec 9>"$e/round09vlm-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED)' "$e/round08t10-supervisor.log" 2>/dev/null \
   || tail -n 1 "$e/round08t10-supervisor.log" 2>/dev/null | grep -q ' CHAIN_STOPPED'; do sleep 60; done
step TRAINING
bash "$t/run.bash"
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
