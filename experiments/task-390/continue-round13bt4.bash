#!/usr/bin/env bash
# Round13b-T4 chain (TASK-390, Claude, delegated, 2026-12-02): round-13b-t4/acquire.bash (waits for the twin ablation
# chain to end) -> run.bash -> eval.bash (fresh confirmation, inclusion rule) -> public-candidate/run.bash round-13b-t4
# only when the inclusion rule passed (criterion: candidate public total > B0 296/500).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-13b-t4"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round13bt4-supervisor.log"; }
exec 9>"$e/round13bt4-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
step ACQUISITION
rc=0; bash "$t/acquire.bash" || rc=$?
if ((rc == 8)); then step T4_RECIPE_FAILED "$(grep ' T4_GATE' "$t/supervisor.log" | tail -1)"; exit 0; fi
((rc == 0)) || exit "$rc"
step TRAINING
bash "$t/run.bash"
step FRESH_CONFIRMATION
bash "$t/eval.bash"
if ! jq -e '.criterion_passed==true' "$t/confirmation-report.json" >/dev/null; then
  step FRESH_NOT_PASSED "$(jq -c '{totals,discordant,vs_B0_pp}' "$t/confirmation-report.json")"; exit 0
fi
step FRESH_PASSED "$(jq -c '{totals,discordant,vs_B0_pp}' "$t/confirmation-report.json")"
rc=0; bash "$e/public-candidate/run.bash" round-13b-t4 || rc=$?
if ((rc == 10)); then step PUBLIC_NOT_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$e/public-candidate/round-13b-t4/public-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step PUBLIC_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$e/public-candidate/round-13b-t4/public-report.json")"
