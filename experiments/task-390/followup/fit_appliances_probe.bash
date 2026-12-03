#!/usr/bin/env bash
# Nonselectable integration of truly newly recorded T5/T6 corrections.
set -euo pipefail
s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$s")"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"; d="$s/snapshots/appliances-three-audits"; a="$e/anchor-ready"; b="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"; hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
x="$d/projected-fit"; value="$x/value-report.json"; labels="$x/value-labels.npz"
[[ "$#" = 2 ]]; expect_value="$1"; expect_labels="$2"
[[ "$(sha256sum "$value" |cut -d' ' -f1)" = "$expect_value" && "$(sha256sum "$labels" |cut -d' ' -f1)" = "$expect_labels" ]]
jq -e --arg v "$expect_labels" --arg c "$(sha256sum "$d/corpus.json" |cut -d' ' -f1)" '.viable and .production_scope and .selection_eligible==false and .manifest_sha256==$c and .labels_sha256==$v' "$value" >/dev/null
jq -e '.selection_eligible==false and .steps==250 and .optimizer_budget==4000 and .no_screen_confirm_public==true' "$d/actor-probe-registration.json" >/dev/null
"$e/runstage.bash" followup-appliances-projected-probe-250 train ./run_python.sh "$e/code/train-lib/iter_recap_specialist.py" --base "$a/deploy/pretrained_model" --anchor-receipt "$a/actor_run.json" --replay "$hist" --corpus "$d/corpus.json" --labels "$labels" --value-report "$value" --output "$d/actor-probe-raw" --steps 250 --warmup 100 --lr 8e-6
k="$d/actor-probe-raw/actor_run.json"
jq -e '.steps==250 and .optimizer_consumed_counts.updates==250 and (.optimizer_consumed_counts | .oracle + .autonomous + .scripted_recovery)==4000 and .optimizer_consumed_counts["verified_episode:796"]>0 and .optimizer_consumed_counts["verified_episode:797"]>0 and ((.optimizer_consumed_counts["episode:795"] // 0) == 0)' "$k" >/dev/null
source "$w/train-env.bash"; cd "$p"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
./run_python.sh "$e/code/canonical_deploy.py" --raw "$d/actor-probe-raw" --base "$a/deploy/pretrained_model" --output "$d/actor-probe-ready"
if [[ ! -s "$d/actor-probe-ready/cpu-smoke.json" ]]; then
 ./run_python.sh "$e/code/smoke_deploy.py" --raw "$d/actor-probe-raw/deploy/pretrained_model" --ready "$d/actor-probe-ready/deploy/pretrained_model" --base "$b" --episode "$e/autonomous/train/T5/seed-4026" --output "$d/actor-probe-ready/cpu-smoke.json"
fi
jq -e '.passed and .raw_ready_max_action_difference<=0.000001' "$d/actor-probe-ready/cpu-smoke.json">/dev/null
echo "FOLLOWUP_APPLIANCES_PROBE_VERIFIED_NOT_NOMINATABLE $(date -Is)"
