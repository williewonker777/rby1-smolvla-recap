#!/usr/bin/env bash
# Round13-iter chain, fresh-seed protocol (TASK-390, Claude, delegated; revived 2026-12-02 20:05 KST before any Round13
# rollout). round-13-iter/acquire.bash (waits for the Round13b-T4 chain to end without a public pass) -> run.bash (T7 k=3
# with recipe-v2 corrections, T10 k=4; VLM-trainable specialists from B0) -> fresh-eval.bash (B0 and each specialist on
# the same 40 fresh seeds 9620-9659; inclusion: specialist > B0) -> public-candidate/run.bash round-13-iter (included
# tasks only) -> combined_public.py (verdict: B0 + every new specialist that passed its fresh test, Round13b T4 included,
# public total > 296). The stood-down burned-seed evaluation is in round-13-iter/stood-down-eval/.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-13-iter"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round13-supervisor.log"; }
exec 9>"$e/round13-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
step ACQUISITION
rc=0; bash "$t/acquire.bash" || rc=$?
if ((rc == 7)); then step NOT_STARTED "$(tail -n 2 "$t/supervisor.log" | head -n 1)"; exit 0; fi
((rc == 0)) || exit "$rc"
test -s "$t/run.bash"
step TRAINING
bash "$t/run.bash"
step FRESH_CONFIRMATION
bash "$t/fresh-eval.bash"
if ! jq -e '.criterion_passed==true' "$t/confirmation-report.json" >/dev/null; then
  step FRESH_NOT_PASSED "$(jq -c '{per_task,pooled}' "$t/confirmation-report.json")"; exit 0
fi
step FRESH_PASSED "$(jq -c '{included,per_task,pooled}' "$t/confirmation-report.json")"
rc=0; bash "$e/public-candidate/run.bash" round-13-iter || rc=$?
((rc == 0 || rc == 10)) || exit "$rc"
step PUBLIC_ROUND13_ONLY "$(jq -c '{target,totals,per_task}' "$e/public-candidate/round-13-iter/public-report.json")"
rc=0; PYTHONDONTWRITEBYTECODE=1 python3 -B "$t/combined_public.py" >/dev/null || rc=$?
r="$e/public-candidate/round-13-iter/combined-public-report.json"
if ((rc == 10)); then step PUBLIC_NOT_PASSED "$(jq -c '{composition,totals,vs_B0_pp,per_task}' "$r")"; exit 0; fi
((rc == 0)) || exit "$rc"
step PUBLIC_PASSED "$(jq -c '{composition,totals,vs_B0_pp,strong_criterion_passed,per_task}' "$r")"
