#!/usr/bin/env bash
# Round05 chain, only after a completed Round04 rejection: R6 TRAIN acquisition (4045-4049) ->
# one registered replay per failed parent -> capped corpus/critic/specialist -> development screen ->
# confirmation only after a development pass. Same structure as continue-round04.bash.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round05-supervisor.log"; }
exec 9>"$e/round05-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
v4="$e/round-04-evaluation"
jq -e '.criterion_passed==false' "$v4/development-report.json" >/dev/null \
  || jq -e '.criterion_passed==false' "$v4/confirmation-report.json" >/dev/null \
  || { step NO_COMPLETED_ROUND04_REJECTION; exit 3; }
grep -q '^PRIOR_SHA = "[0-9a-f]\{64\}"' "$e/round-05-training/build_corpus.py" \
  || { step ROUND05_CORPUS_PRIOR_NOT_PINNED; exit 3; }

if [[ ! -s "$e/round-05-acquisition/full-train-cohort.json" ]]; then
  step R6_TRAIN_ACQUISITION_CHECK
  bash "$e/round-05-acquisition/run.bash" --check-only
  step R6_TRAIN_ACQUISITION
  bash "$e/round-05-acquisition/run.bash"
fi
step R6_COHORT "$(jq -c '[.episodes[]|select(.original_success)]|length' "$e/round-05-acquisition/full-train-cohort.json")/50 original successes"

if [[ ! -s "$e/round-05-replays/repair-index.json" ]]; then
  step REPLAY_PREFLIGHT
  bash "$e/round-05-replays/run.bash" --check-only
  step REPLAY_FAILED_PARENTS
  bash "$e/round-05-replays/run.bash"
fi
jq -e '.complete==true and .corrected_successes>0' "$e/round-05-replays/repair-index.json" >/dev/null \
  || { step NO_VERIFIED_RECOVERY; exit 10; }
step REPLAYS "$(jq -c '{corrected_successes,failed_changed_teacher,excluded_no_takeover}' "$e/round-05-replays/repair-index.json")"

step TRAINING
bash "$e/round-05-training/run.bash"

step DEVELOPMENT_SCREEN
rc=0; bash "$e/round-05-evaluation/run.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c .totals "$e/round-05-evaluation/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c .totals "$e/round-05-evaluation/development-report.json")"

step CONFIRMATION
rc=0; bash "$e/round-05-evaluation/run.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$e/round-05-evaluation/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$e/round-05-evaluation/confirmation-report.json")"
