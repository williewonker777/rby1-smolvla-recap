#!/usr/bin/env bash
set -euo pipefail
i="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$i")"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"; m="$e/anchor-ready"; b="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"; h="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
(cd "$e/code"; sha256sum -c --quiet training-seal.sha256)
jq -e '.excluded_from_nomination and .steps==250' "$i/actor-probe-registration.json" >/dev/null
"$e/runstage.bash" interim-integrated-actor-250 train ./run_python.sh "$e/code/train-lib/iter_recap_specialist.py" --base "$m/deploy/pretrained_model" --anchor-receipt "$m/actor_run.json" --replay "$h" --corpus "$i/corpus.json" --labels "$i/value/value-labels.npz" --value-report "$i/value/value-report.json" --output "$i/actor-probe-raw" --steps 250 --warmup 100 --lr 8e-6
jq -e '.steps==250 and .optimizer_consumed_counts.updates==250 and .optimizer_consumed_counts.verified_script>0 and .optimizer_consumed_counts.verified_script==.optimizer_consumed_counts.scripted_recovery and (.optimizer_consumed_counts | .oracle + .autonomous + .scripted_recovery)==4000' "$i/actor-probe-raw/actor_run.json" >/dev/null
source "$w/train-env.bash"; cd "$p"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
./run_python.sh "$e/code/canonical_deploy.py" --raw "$i/actor-probe-raw" --base "$m/deploy/pretrained_model" --output "$i/actor-probe-ready"
if [[ ! -f "$i/actor-probe-ready/cpu-smoke.json" ]]; then
 ./run_python.sh "$e/code/smoke_deploy.py" --raw "$i/actor-probe-raw/deploy/pretrained_model" --ready "$i/actor-probe-ready/deploy/pretrained_model" --base "$b" --episode "$w/human-correction-study/control/train/T3/seed-4020" --output "$i/actor-probe-ready/cpu-smoke.json"
fi
jq -e '.passed and .raw_ready_max_action_difference<=0.000001' "$i/actor-probe-ready/cpu-smoke.json" >/dev/null; echo "VERIFIED_NONSELECTABLE_INTERMEDIATE_MODEL $(date -Is)"
