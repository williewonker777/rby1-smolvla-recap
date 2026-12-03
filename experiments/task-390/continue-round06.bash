#!/usr/bin/env bash
# Round06 chain (TASK-390, Claude). Waits for round-06-repeat/acquire.bash to finish with ACQUISITION_DONE, then
# round-06-repeat/run.bash (corpus -> features -> critic -> labels -> 60,000-step actor -> deploy/smoke/probe),
# then the development screen (9390-9393, reused R1/B0; candidate > R1 and >= B0) and, after a pass, the
# confirmation (9560-9579, reused R1/B0; superiority over B0: point >= +5 pp and lower95 > 0).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-06-repeat"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round06-supervisor.log"; }
exec 9>"$e/round06-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
step WAIT_ACQUISITION
while pgrep -f 'round-06-repeat/acquire[.]bash' >/dev/null; do
  sleep 60
done
grep -q ' ACQUISITION_DONE ' "$e/round06-supervisor.log" || { step ACQUISITION_NOT_DONE; exit 4; }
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
