#!/usr/bin/env bash
# Round04r chain (Round04q with Monte Carlo advantages; copy of continue-round04q.bash, names change).
# Starts only when no Round04q process is alive. Round04q text: Round04q chain (Round04p with cleaned labels). Starts only when no Round04p/Round05p process is alive
# (Round04p was stopped by Claude after its 20,000-step probe), then: labels -> 60,000-step actor (20k probe
# beside it) -> deploy/smoke/probe -> development screen (9390-9393, reused R1/B0) -> confirmation
# (9560-9579, reused R1/B0) only after a development pass; confirmation criterion = superiority over B0.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-04r-mc"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round04r-supervisor.log"; }
exec 9>"$e/round04r-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
step WAIT_NO_ROUND04Q
while pgrep -f 'continue-round04q[.]bash|round-04q-smooth/(run|eval)[.]bash|round-04q-smooth/actor_from_base[.]py|round-04q-cfg/continue[.]bash' >/dev/null; do
  sleep 30
done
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
