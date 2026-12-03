#!/usr/bin/env bash
# Round06-spec (TASK-390, Claude): B0 init (CPU) -> per-task RECAP specialists for T3, T7, T10 on GPU 0 through
# runstage.bash, one at a time (actor_specialist.py; Round06 labels; steps = B0's 2.12 passes over the task's
# frames) -> canonical deploy -> CPU reload smoke on a TRAIN rollout of the same task. Never evaluates a policy.
# Re-entrant: finished steps are skipped; a failed step stops the chain.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$c/training.lock"; flock -n 9
(cd "$c" && python3 -B make_actor.py --check >/dev/null)
jq -e '.viable==true and .n_step==100000' "$e/round-06-repeat/labels/value-report.json" >/dev/null
if [[ ! -s "$c/init/init-check.json" ]]; then
  step PREPARE_B0_INIT
  py "$c/actor_specialist.py" prepare
fi
jq -e '.kind=="round06spec-init-from-b0-v1" and .tensors_equal_to_base>0' "$c/init/init-check.json" >/dev/null
for task in T3 T7 T10; do
  if [[ ! -s "$c/actor-raw-$task/actor_run.json" ]]; then
    step "TRAIN_SPECIALIST_$task"
    "$e/runstage.bash" "round06spec-$task-actor" train ./run_python.sh -B "$c/actor_specialist.py" train --task "$task"
  fi
  if [[ ! -d "$c/actor-ready-$task" ]]; then
    step "CANONICAL_DEPLOY_$task"
    py "$e/code/canonical_deploy.py" --raw "$c/actor-raw-$task" --base "$c/init/pretrained_model" --output "$c/actor-ready-$task"
  fi
  if [[ ! -s "$c/actor-ready-$task/cpu-smoke.json" ]]; then
    step "CPU_RELOAD_SMOKE_$task"
    py "$e/code/smoke_deploy.py" --raw "$c/actor-raw-$task/deploy/pretrained_model" \
      --ready "$c/actor-ready-$task/deploy/pretrained_model" --base "$b0" \
      --episode "$e/round-04-acquisition/autonomous/train/$task/seed-4041" --frame 0 \
      --output "$c/actor-ready-$task/cpu-smoke.json"
  fi
  jq -e '.passed==true' "$c/actor-ready-$task/cpu-smoke.json" >/dev/null
  step "SPECIALIST_READY_$task" "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/actor-raw-$task/actor_run.json")"
done
step ROUND06SPEC_CANDIDATE_READY
