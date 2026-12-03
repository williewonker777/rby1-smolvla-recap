#!/usr/bin/env bash
# Phase B uses a new TRAIN cohort and never reopens or overwrites Round01.
set -euo pipefail
n="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$n")"; s="$e/followup"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
r="$s/next-behavior"; ca="$n/specialist-ready/deploy/pretrained_model"; b="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"; r1="$w/runs/recap-pair/R1/deploy/pretrained_model"
step(){ printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$n/logs/phase-events.log"; }
exec 9>"$n/round02-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED code=$rc line=$LINENO (not a pass; inspect receipts)"; fi' EXIT
source "$w/train-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$n/code:$s/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
py(){ ./run_python.sh "$@"; }
step AWAIT_AUTHORIZED_COMPLETE_R3_TRAIN_COHORT
until [[ -s "$r/full-train-cohort.json" ]]; do
 if [[ -s "$e/round-01/evaluation-pipeline-report.json" ]]; then step ROUND01_VERIFIED_NO_AUTO_ROUND02; exit 0; fi
 if ! tmux has-session -t '=task390-next-after-rejection' 2>/dev/null; then
  [[ -s "$r/full-train-cohort.json" ]] && break
  step MISSING_AUTHORIZED_TRAIN_COHORT_NO_SUBSTITUTION; exit 4
 fi
 sleep 60
done
(cd "$n"; sha256sum --quiet -c round2-source-seal.sha256)
(cd "$e/code"; sha256sum --quiet -c training-seal.sha256)
step LATEST_POLICY_FAILED_PARENT_REPLAYS
if [[ ! -s "$n/repair-index.json" ]]; then
 bash "$n/run_latest_repairs.bash" >"$n/logs/latest-repairs.log" 2>&1
fi
if ! jq -e '.complete and .valid_latest_behavior_rollouts==50 and .eligible_for_specialist and .corrected_successes>0' "$n/repair-index.json" >/dev/null; then
 step NO_VERIFIED_LATEST_CORRECTION; exit 10
fi
pr="$s/snapshots/appliances-three-audits"
step BUILD_SAME_FAMILY_CUMULATIVE_CORPUS
if [[ ! -s "$n/corpus.json" ]]; then
 su=(); q="$s/audited/t4-contact-calibrated-4025.json"
 if [[ -s "$q" ]] && jq -e '.original_success==true and .cut!=null' "$q">/dev/null; then su+=(--supplement "$q"); fi
 py "$n/code/round2_corpus.py" --prior "$pr/corpus.json" --cohort "$r/full-train-cohort.json" --children "$n/repair-index.json" "${su[@]}" --output "$n/corpus.json"
fi
step REFIT_OOF_CRITIC_PROJECT_INTO_VALID_RETURNS
if [[ ! -s "$n/value/fit-receipt.json" ]]; then
 py "$n/code/round2_projected_value.py" --corpus "$n/corpus.json" --cache "$n/value-features" --prior-cache "$pr/projected-fit/features" --baseline-report "$pr/projected-fit/value-report.json" --output "$n/value" > "$n/logs/round2-value.log" 2>&1
fi
choice="$(py "$n/code/select_round2_value.py" preferred)"
if [[ "$choice" = fixed_equal_prior_and_latest_ensemble ]]; then
 step PRIMARY_COMPLETE_VALUE_FIT_BELOW_GATE_TRY_FIXED_HALF_ENSEMBLE
 if [[ ! -s "$n/value-ensemble/fit-receipt.json" ]]; then
  py "$n/code/round2_value_ensemble.py" --prior "$pr/projected-fit" --primary "$n/value" --corpus "$n/corpus.json" --cache "$n/value-features" --output "$n/value-ensemble" --production --cohort "$r/full-train-cohort.json" --repairs "$n/repair-index.json" >"$n/logs/round2-value-ensemble.log" 2>&1
 fi
fi
py "$n/code/select_round2_value.py" select
value="$(py "$n/code/select_round2_value.py" read)"
step FIXED_ANCHOR_SPECIALIST_TRAIN
if [[ ! -s "$n/actor-registration.json" ]]; then py "$n/code/verify_round2_train.py" register; fi
"$e/runstage.bash" round02-specialist train ./run_python.sh "$e/code/train-lib/iter_recap_specialist.py" --base "$e/anchor-ready/deploy/pretrained_model" --anchor-receipt "$e/anchor-ready/actor_run.json" --replay "$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED" --corpus "$n/corpus.json" --labels "$value/value-labels.npz" --value-report "$value/value-report.json" --output "$n/specialist-raw" --steps 1500 --warmup 100 --lr 8e-6
py "$e/code/canonical_deploy.py" --raw "$n/specialist-raw" --base "$e/anchor-ready/deploy/pretrained_model" --output "$n/specialist-ready"
if [[ ! -s "$n/specialist-ready/cpu-smoke.json" ]]; then
 py "$e/code/smoke_deploy.py" --raw "$n/specialist-raw/deploy/pretrained_model" --ready "$ca" --base "$b" --episode "$r/autonomous/train/T5/seed-4030" --output "$n/specialist-ready/cpu-smoke.json"
fi
if [[ ! -s "$n/candidate-lineage-attestation.json" ]]; then py "$n/code/verify_round2_train.py" verify; fi
step FROZEN_NEXT_CANDIDATE_POLICY_ONLY_EVALUATION
bash "$n/run_policy_evaluation.bash" >"$n/logs/policy-evaluation.log" 2>&1
step INDEPENDENT_ROUND02_EVIDENCE_COMPLETE
