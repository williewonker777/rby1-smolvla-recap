#!/usr/bin/env bash
# Round06-spec chain (TASK-390, Claude): round-06-spec/run.bash (B0 init, specialists T3/T7/T10 on GPU 0), then the
# development screen (9390-9393; candidate = B0 + specialists; candidate > R1 and >= B0 over the 40 trials) and, after a
# pass, the confirmation (9560-9579; superiority over B0: point >= +5 pp and lower95 > 0).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-06-spec"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round06spec-supervisor.log"; }
exec 9>"$e/round06spec-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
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
