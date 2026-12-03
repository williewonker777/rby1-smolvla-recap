#!/usr/bin/env bash
# Round04p chain (pi*0.6 items 2, 5, 6, 7). The Round04c confirmation owns the GPU until it logs
# CONFIRMATION_DONE and its process exits; only then: train -> development screen (9410-9413)
# -> confirmation (9600-9619) only after a development pass. A Round04c STOPPED never starts this.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-04p-paper"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round04p-supervisor.log"; }
exec 9>"$e/round04p-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
start=$(grep -n "CONFIRMATION_START" "$e/round04c-supervisor.log" | tail -1 | cut -d: -f1)
[[ -n "$start" ]]
step WAIT_ROUND04C_CONFIRMATION
while :; do
  if tail -n +"$start" "$e/round04c-supervisor.log" | grep -q "STOPPED"; then step ROUND04C_STOPPED_NOT_STARTING; exit 3; fi
  if tail -n +"$start" "$e/round04c-supervisor.log" | grep -q "CONFIRMATION_DONE" \
     && ! pgrep -f 'round-04c-controls/[c]onfirm.bash' >/dev/null; then break; fi
  sleep 60
done
step ROUND04C_DONE "$(grep CONFIRMATION_DONE "$e/round04c-supervisor.log" | tail -1 | cut -c27-400)"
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
