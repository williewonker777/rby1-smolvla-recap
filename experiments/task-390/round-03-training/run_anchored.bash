#!/usr/bin/env bash
# Fresh 16-step smoke then one fixed 1,500-step candidate; never policy evaluation.
set -euo pipefail
t="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$t")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
anchor="$e/anchor-ready/deploy/pretrained_model"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
witness="$e/round-03-acquisition/autonomous/train/T1/seed-4035"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$t:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
if [[ "${1:-}" == "--check-only" && $# == 1 ]]; then py "$t/run_actor.py" check; exit; fi
if [[ "${1:-}" == "--adopt-value" && $# == 1 ]]; then py "$t/run_actor.py" adopt-value; exit; fi
[[ $# == 0 ]]
exec 9>"$t/anchored-actor.lock"; flock -n 9
[[ -s "$t/actor-contract.json" ]] || py "$t/run_actor.py" register
py "$t/run_actor.py" verify
for mode in smoke train; do
  raw="$t/actor-$mode-raw"; ready="$t/actor-$mode-ready"
  if [[ ! -s "$t/actor-$mode-audit.json" ]]; then
    [[ ! -e "$raw" && ! -e "$ready" && ! -e "$ready.pending" ]]
    "$e/runstage.bash" "round03-anchor-$mode" train ./run_python.sh -B "$t/run_actor.py" "$mode"
    test -s "$raw/actor_run.json" && test -s "$raw/retention-overlay-receipt.json"
    py "$e/code/canonical_deploy.py" --raw "$raw" --base "$anchor" --output "$ready"
    py "$e/code/smoke_deploy.py" --raw "$raw/deploy/pretrained_model" --ready "$ready/deploy/pretrained_model" \
        --base "$b0" --episode "$witness" --frame 0 --output "$ready/cpu-smoke.json"
  fi
  py "$t/verify_actor_stage.py" "$mode"
done
echo "AUDITED_ROUND03_CANDIDATE_NO_BEHAVIOR_CLAIM"
