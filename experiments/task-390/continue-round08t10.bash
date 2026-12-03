#!/usr/bin/env bash
# Round08-T10 chain (TASK-390, Claude, delegated): round-08-t10/acquire.bash (waits for Round07-long) -> run.bash ->
# development screen (9390-9393, T10 fresh; candidate > R1 and >= B0) -> after a pass, the confirmation (9560-9579;
# superiority over B0). Every simulator/GPU stage goes through runstage.bash.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-08-t10"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round08t10-supervisor.log"; }
exec 9>"$e/round08t10-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (ACQUISITION_DONE|ACQ_STOPPED)' "$t/supervisor.log" 2>/dev/null; do sleep 60; done
grep -q ' ACQUISITION_DONE' "$t/supervisor.log"
step TRAINING
bash "$t/run.bash"
step DEVELOPMENT_SCREEN
rc=0; bash "$t/eval.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"
step CONFIRMATION
rc=0; bash "$t/eval.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$t/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$t/confirmation-report.json")"
