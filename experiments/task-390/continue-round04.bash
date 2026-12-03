#!/usr/bin/env bash
# Round04 chain (Claude-run after the Codex session hit its usage limit):
# R5 TRAIN acquisition (already running) -> one registered replay per failed parent ->
# capped corpus/critic/specialist -> development screen -> confirmation only after a development pass.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round04-supervisor.log"; }
exec 9>"$e/round04-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT

acquisition_active() {
  pgrep -f 'round-04-acquisition/run.bash|round-04-acquisition/acquire.py' >/dev/null
}

step AWAIT_R5_TRAIN_ACQUISITION
while acquisition_active; do sleep 60; done
if [[ ! -s "$e/round-04-acquisition/full-train-cohort.json" ]]; then
  step ACQUISITION_ENDED_WITHOUT_COMPLETE_COHORT; exit 3
fi
step R5_COHORT "$(jq -c '[.episodes[]|select(.original_success)]|length' "$e/round-04-acquisition/full-train-cohort.json")/50 original successes"

if [[ ! -s "$e/round-04-replays/repair-index.json" ]]; then
  step REPLAY_PREFLIGHT
  bash "$e/round-04-replays/run.bash" --check-only
  step REPLAY_FAILED_PARENTS
  bash "$e/round-04-replays/run.bash"
fi
jq -e '.complete==true and .corrected_successes>0' "$e/round-04-replays/repair-index.json" >/dev/null \
  || { step NO_VERIFIED_RECOVERY; exit 10; }
step REPLAYS "$(jq -c '{corrected_successes,failed_changed_teacher,excluded_no_takeover}' "$e/round-04-replays/repair-index.json")"

step TRAINING
bash "$e/round-04-training/run.bash"

step DEVELOPMENT_SCREEN
rc=0; bash "$e/round-04-evaluation/run.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c .totals "$e/round-04-evaluation/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c .totals "$e/round-04-evaluation/development-report.json")"

step CONFIRMATION
rc=0; bash "$e/round-04-evaluation/run.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$e/round-04-evaluation/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$e/round-04-evaluation/confirmation-report.json")"
