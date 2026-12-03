#!/usr/bin/env bash
# Persistent continuation after acquisitions. Each publication has a verification gate.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"; d="$e/round-01"; c="$e/code"; lib="$c/train-lib"; hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"; old="$w/human-correction-study/control"; b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"; r1="$w/runs/recap-pair/R1/deploy/pretrained_model"
exec 9>"$d/supervisor.lock"; flock -n 9 || exit 2
state() {
 printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/logs/iteration-events.log"
}
trap 'rc=$?; if ((rc)); then state "STOP code=$rc line=$LINENO: inspect last receipt; no nomination or model overwrite implied"; fi' EXIT
(cd "$c"; sha256sum -c --quiet training-seal.sha256); (cd "$p"; sha256sum -c --quiet "$c/production-dependencies.sha256")
(cd "$e"; sha256sum -c --quiet registration.sha256)
source "$w/train-env.bash"; cd "$p"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$lib:$p/vla_lab/scripts:$p/scripts"
py() { ./run_python.sh "$@"; }
state WAIT_VERIFIED_ACQUISITION
until grep -q '^ALL_PARENTS_REPAIR_DECISIONS_COMPLETE ' "$e/logs/repairs-runner.log"; do
 if ! tmux has-session -t '=task390-recap-repairs' 2>/dev/null; then state ACQUISITION_REQUIRES_RECONCILIATION; exit 4; fi
 sleep 15
done
grep -q '^ACQUISITION_COMPLETE ' "$e/logs/parents-runner.log"
jq -e '.passed and .raw_ready_max_action_difference<=0.000001' "$e/anchor-ready/cpu-smoke.json" >/dev/null
jq -e '.episodes==700 and .finite and .binding_match' "$e/cache/precompute-audit.json" >/dev/null
if [[ ! -s "$e/branch-index.json" ]]; then state INDEPENDENTLY_AUDIT_ALL_BRANCHES; py "$c/audit_acquisition.py" --output "$e/branch-index.json"; fi
jq -e '.complete and .fresh_verified_repairs>=1 and (.new_parents|length)==50' "$e/branch-index.json" >/dev/null
if [[ ! -s "$d/corpus.json" ]]; then state BUILD_CUMULATIVE_CORPUS; py "$lib/iter_recap_corpus.py" --base "$hist" --old "$old" --recent "$e/autonomous" --branches "$e/branch-index.json" --output "$d/corpus.json"; fi
if [[ ! -s "$d/value/value-report.json" ]]; then
 state REFIT_CURRENT_OOF_VALUE_CPU; py "$lib/iter_recap_value.py" cache --corpus "$d/corpus.json" --cache "$e/cache/features" --output "$d/value" >"$e/logs/iter-value-cache.log" 2>&1
 py "$lib/iter_recap_value.py" fit --corpus "$d/corpus.json" --cache "$e/cache/features" --output "$d/value" >"$e/logs/iter-value-fit.log" 2>&1
fi
if ! jq -e '.viable and .production_scope and .passed and (.family_folds|length)>0 and .labels_sha256' "$d/value/value-report.json">/dev/null; then state CRITIC_VIABILITY_FAILED; exit 10; fi
state TRAIN_FROZEN_ANCHOR_SPECIALIST
"$e/runstage.bash" round01-specialist train ./run_python.sh "$lib/iter_recap_specialist.py" --base "$e/anchor-ready/deploy/pretrained_model" --anchor-receipt "$e/anchor-ready/actor_run.json" --replay "$hist" --corpus "$d/corpus.json" --labels "$d/value/value-labels.npz" --value-report "$d/value/value-report.json" --output "$d/specialist-raw" --steps 1500 --warmup 100 --lr 8e-6
py "$c/canonical_deploy.py" --raw "$d/specialist-raw" --base "$e/anchor-ready/deploy/pretrained_model" --output "$d/specialist-ready"
if [[ ! -s "$d/specialist-ready/cpu-smoke.json" ]]; then state VERIFY_RELOADED_ACTION_CHUNKS; py "$c/smoke_deploy.py" --raw "$d/specialist-raw/deploy/pretrained_model" --ready "$d/specialist-ready/deploy/pretrained_model" --base "$b0" --episode "$old/train/T3/seed-4020" --output "$d/specialist-ready/cpu-smoke.json"; fi
if [[ ! -s "$d/lineage-verification.json" ]]; then state RECOMPUTE_INDEPENDENT_LINEAGE; py "$c/verify_lineage.py"; fi
state START_POLICY_ONLY_EVALUATIONS
py "$c/run_evaluation_pipeline.py" --round round-01 --candidate "$d/specialist-ready/deploy/pretrained_model" --r1 "$r1" --b0 "$b0" --public-seeds "$p/vla_lab/eval_seeds" --runner "$e/runstage.bash" --workdir "$p"
py "$c/verify_promotion.py" round-01
state VERIFIED_SCIENTIFIC_RESULT
