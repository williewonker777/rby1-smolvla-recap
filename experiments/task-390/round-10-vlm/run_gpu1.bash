#!/usr/bin/env bash
# Round10-vlm GPU-1 training (TASK-390, Claude, delegated; user allowed GPU 1 at 14:15). VLM-trainable specialists for
# T9, T2, T4 (actor_vlm_all.py; T8 deferred) on the RTX 5070 through round-06-n50/runstage_gpu1.bash (gpu1.lock,
# CUDA_VISIBLE_DEVICES=1, meter scoped to GPU 1) -> canonical deploy -> CPU reload smoke. Waits until the Round09 T10
# training stage has started on GPU 0 (that stage reads the GPU-0 meter scope written at 14:16). Starts no new training
# once the Round09 development screen has begun: Isaac allocates about 3.5 GB on GPU 1, which does not fit beside a
# 9 GB VLM training on the 12 GB card. Never evaluates a policy. Re-entrant; a failed step stops.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/run-gpu1.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "GPU1_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -q '^START round09vlm-T10-actor ' "$e/logs/stage-events.log"; do sleep 30; done
jq -e '.indices==[0]' "$w/human-correction-study/locks/meter-gpu-scope.json" >/dev/null
step GPU1_START
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(cd "$c" && python3 -B make_actor.py --check >/dev/null)
for task in T9 T2 T4; do
  if [[ ! -s "$c/actor-raw-$task/actor_run.json" ]]; then
    if grep -q ' DEVELOPMENT_SCREEN' "$e/round09vlm-supervisor.log" 2>/dev/null; then step GPU1_DEFERRED "$task"; break; fi
    step "TRAIN_VLM_GPU1_$task"
    bash "$e/round-06-n50/runstage_gpu1.bash" "round10vlm-$task-actor" ./run_python.sh -B "$c/actor_vlm_all.py" train --task "$task" --output "$c/actor-raw-$task"
  fi
  if [[ ! -d "$c/actor-ready-$task" ]]; then
    step "CANONICAL_DEPLOY_$task"
    ./run_python.sh -B "$e/code/canonical_deploy.py" --raw "$c/actor-raw-$task" --base "$e/round-06-spec/init/pretrained_model" --output "$c/actor-ready-$task"
  fi
  if [[ ! -s "$c/actor-ready-$task/cpu-smoke.json" ]]; then
    step "CPU_RELOAD_SMOKE_$task"
    ./run_python.sh -B "$e/code/smoke_deploy.py" --raw "$c/actor-raw-$task/deploy/pretrained_model" \
      --ready "$c/actor-ready-$task/deploy/pretrained_model" --base "$b0" \
      --episode "$e/round-04-acquisition/autonomous/train/$task/seed-4041" --frame 0 --output "$c/actor-ready-$task/cpu-smoke.json"
  fi
  jq -e '.passed==true' "$c/actor-ready-$task/cpu-smoke.json" >/dev/null
  step "SPECIALIST_READY_$task" "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/actor-raw-$task/actor_run.json")"
done
step GPU1_DONE
