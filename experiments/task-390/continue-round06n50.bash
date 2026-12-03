#!/usr/bin/env bash
# Round06-N50 control chain (TASK-390, Claude; user request 2026-11-30). round-06-n50/run.bash (N = 50 labels, actor on
# GPU 1), then the development screen (9390-9393, reused R1/B0; candidate > R1 and >= B0) and, after a pass, the
# confirmation (9560-9579, reused R1/B0; superiority over B0). Evaluations run on GPU 0 like the reused R1/B0 groups,
# through runstage.bash, so they wait for any other GPU-0 stage (simulator.lock).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-06-n50"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round06n50-supervisor.log"; }
exec 9>"$e/round06n50-chain.lock"; flock -n 9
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
