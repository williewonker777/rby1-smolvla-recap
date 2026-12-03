#!/usr/bin/env bash
# Non-gating CPU diagnostic: code/probe_repeats.py on each Round06-spec specialist, restricted to its own task's
# repeated scenes, as soon as its deploy smoke has passed. TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"; c="$e/round-06-spec"
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$w/lightwheel_rby1_transfer/vla_lab/scripts:$w/lightwheel_rby1_transfer/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for task in T3 T7 T10; do
  until jq -e '.passed==true' "$c/actor-ready-$task/cpu-smoke.json" >/dev/null 2>&1; do sleep 30; done
  out="$e/diagnostics/repeat-probe-round06spec-$task.json"
  [[ -s "$out" ]] || nice -n 10 ./run_python.sh -B "$e/code/probe_repeats.py" --policy "$c/actor-ready-$task/deploy/pretrained_model" \
    --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" --corpus "$e/round-06-repeat/corpus.json" \
    --tasks "$task" --output "$out" --k 8
  echo "SPEC_PROBE_DONE $task $(date -Is)"
done
