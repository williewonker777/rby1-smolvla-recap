#!/usr/bin/env bash
# Round09-vlm training (TASK-390, Claude, delegated): link the Round07-vlm T3 specialist; train the VLM-trainable T7
# specialist (round-07-vlm/actor_vlm.py, Round06 data) and T10 specialist (actor_t10.py, Round08-T10 data) on GPU 0
# through runstage.bash -> canonical deploy -> CPU reload smoke. Never evaluates a policy. Re-entrant; a failed step stops.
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
(cd "$c" && python3 -B make_files.py --check >/dev/null)
(cd "$e/round-07-vlm" && python3 -B make_actor.py --check >/dev/null)
jq -e '.passed==true' "$e/round-07-vlm/actor-ready-T3/cpu-smoke.json" >/dev/null
[[ -e "$c/actor-ready-T3" ]] || ln -s ../round-07-vlm/actor-ready-T3 "$c/actor-ready-T3"
declare -A TRAINER=([T7]="$e/round-07-vlm/actor_vlm.py" [T10]="$c/actor_t10.py")
for task in T7 T10; do
  if [[ ! -s "$c/actor-raw-$task/actor_run.json" ]]; then
    step "TRAIN_VLM_SPECIALIST_$task"
    "$e/runstage.bash" "round09vlm-$task-actor" train ./run_python.sh -B "${TRAINER[$task]}" train --task "$task" --output "$c/actor-raw-$task"
  fi
  if [[ ! -d "$c/actor-ready-$task" ]]; then
    step "CANONICAL_DEPLOY_$task"
    py "$e/code/canonical_deploy.py" --raw "$c/actor-raw-$task" --base "$e/round-06-spec/init/pretrained_model" --output "$c/actor-ready-$task"
  fi
  if [[ ! -s "$c/actor-ready-$task/cpu-smoke.json" ]]; then
    step "CPU_RELOAD_SMOKE_$task"
    py "$e/code/smoke_deploy.py" --raw "$c/actor-raw-$task/deploy/pretrained_model" \
      --ready "$c/actor-ready-$task/deploy/pretrained_model" --base "$b0" \
      --episode "$e/round-04-acquisition/autonomous/train/$task/seed-4041" --frame 0 --output "$c/actor-ready-$task/cpu-smoke.json"
  fi
  jq -e '.passed==true' "$c/actor-ready-$task/cpu-smoke.json" >/dev/null
  step "SPECIALIST_READY_$task" "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/actor-raw-$task/actor_run.json")"
done
step ROUND09VLM_CANDIDATE_READY
