#!/usr/bin/env bash
# Round10-vlm chain (TASK-390, Claude, delegated): waits until the Round09-vlm chain has ended and the GPU-1 specialists
# (T9, T2, T4) are ready, then the development screen (9390-9393; candidate > R1 and >= B0) and, after a pass, the
# confirmation (9560-9579; superiority over B0) of B0 + VLM specialists on T2, T3, T4, T7, T9, T10.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-10-vlm"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round10vlm-supervisor.log"; }
exec 9>"$e/round10vlm-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (CONFIRMATION_PASSED|CONFIRMATION_NOT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$e/round09vlm-supervisor.log" 2>/dev/null \
   && grep -qE ' (GPU1_DONE|GPU1_DEFERRED|GPU1_STOPPED)' "$t/supervisor.log" 2>/dev/null; do sleep 60; done
grep -q ' GPU1_DONE' "$t/supervisor.log"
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
