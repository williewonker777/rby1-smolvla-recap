#!/usr/bin/env bash
# Round04b chain: after the anchor diagnostic, train the plain-prompt RECAP specialist on the sealed
# Round04 corpus/labels, then the development screen (9390-9393) and confirmation only after a pass.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; d="$e/round-04b-plain"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round04b-supervisor.log"; }
exec 9>"$e/round04b-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
step AWAIT_ANCHOR_DIAGNOSTIC
while pgrep -f '[r]un-anchor.bash' >/dev/null || tmux has-session -t '=task390-anchor-diag' 2>/dev/null; do sleep 30; done
step ANCHOR_DIAGNOSTIC_TOTAL "$(jq -s 'map(.successes)|add' "$e"/round-04-evaluation/development/anchor/T*/summary.json 2>/dev/null)"
step TRAINING
bash "$d/run.bash"
step DEVELOPMENT_SCREEN
rc=0; bash "$d/eval.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c .totals "$d/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c .totals "$d/development-report.json")"
step CONFIRMATION
rc=0; bash "$d/eval.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$d/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$d/confirmation-report.json")"
