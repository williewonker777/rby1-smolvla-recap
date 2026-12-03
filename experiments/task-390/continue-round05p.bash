#!/usr/bin/env bash
# Round05p chain (second paper iteration). Waits until the Round04p supervisor has finished, then:
# P1 TRAIN acquisition (4045-4049) -> one registered replay per failed parent -> capped corpus, critic and
# 60,000-step actor from smolvla_base -> development screen (9420-9423) -> confirmation (9620-9639) only after
# a development pass. Does not start when Round04p stopped on an error, when P1 is already superior to B0
# (public evaluation comes first), or when P1 scored no more than R1 on its development screen (analyse first).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; v4="$e/round-04p-paper"; t="$e/round-05p-training"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round05p-supervisor.log"; }
exec 9>"$e/round05p-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
log4="$e/round04p-supervisor.log"
step WAIT_ROUND04P
since() { local start; start=$(grep -n "WAIT_ROUND04C_CONFIRMATION" "$log4" | tail -1 | cut -d: -f1); tail -n +"${start:-1}" "$log4"; }
while :; do
  if since | grep "STOPPED" >/dev/null; then step ROUND04P_STOPPED_NOT_STARTING; exit 3; fi
  if since | grep -E "DEVELOPMENT_NOT_PASSED|CONFIRMATION_NOT_PASSED|CONFIRMATION_PASSED" >/dev/null \
     && ! pgrep -f '[c]ontinue-round04p.bash' >/dev/null; then break; fi
  sleep 60
done
step ROUND04P_DONE "$(since | grep -E "DEVELOPMENT_NOT_PASSED|CONFIRMATION_NOT_PASSED|CONFIRMATION_PASSED" | tail -1 | cut -c27-400)"
if [[ -s "$v4/confirmation-report.json" ]] \
   && jq -e '.vs_B0_pp.point >= 4.999999 and .vs_B0_pp.lower95 > 0' "$v4/confirmation-report.json" >/dev/null; then
  step P1_SUPERIOR_TO_B0_PUBLIC_EVALUATION_FIRST; exit 0
fi
if ! jq -e '.totals.candidate > .totals.R1' "$v4/development-report.json" >/dev/null; then
  step P1_NOT_ABOVE_R1_ANALYSE_FIRST "$(jq -c .totals "$v4/development-report.json")"; exit 0
fi

if [[ ! -s "$e/round-05p-acquisition/full-train-cohort.json" ]]; then
  step P1_TRAIN_ACQUISITION_CHECK
  bash "$e/round-05p-acquisition/run.bash" --check-only
  step P1_TRAIN_ACQUISITION
  bash "$e/round-05p-acquisition/run.bash"
fi
step P1_COHORT "$(jq -c '[.episodes[]|select(.original_success)]|length' "$e/round-05p-acquisition/full-train-cohort.json")/50 original successes"

if [[ ! -s "$e/round-05p-replays/repair-index.json" ]]; then
  step REPLAY_PREFLIGHT
  bash "$e/round-05p-replays/run.bash" --check-only
  step REPLAY_FAILED_PARENTS
  bash "$e/round-05p-replays/run.bash"
fi
jq -e '.complete==true and .corrected_successes>0' "$e/round-05p-replays/repair-index.json" >/dev/null \
  || { step NO_VERIFIED_RECOVERY; exit 10; }
step REPLAYS "$(jq -c '{corrected_successes,failed_changed_teacher,excluded_no_takeover}' "$e/round-05p-replays/repair-index.json")"

step TRAINING
rc=0; bash "$t/run.bash" || rc=$?
if ((rc == 10)); then step VALUE_GATE_FAILED "$(jq -c .checks "$t/value/value-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"

step DEVELOPMENT_SCREEN
rc=0; bash "$t/eval.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c '{totals,per_task}' "$t/development-report.json")"

step CONFIRMATION
rc=0; bash "$t/eval.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_P1_pp,vs_B0_pp}' "$t/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_P1_pp,vs_B0_pp}' "$t/confirmation-report.json")"
