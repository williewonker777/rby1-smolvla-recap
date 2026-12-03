#!/usr/bin/env bash
# Diverse-T4 test, arm "twin-mono" (TASK-390, Claude, 2026-12-03): the no-advantage-text twin of the Round13b T4 specialist on
# the same Round13b-T4 corpus (twin_mono_t4.py from make_copies.py), GPU 0 through runstage.bash (waits for the simulator lock),
# then the twin canonical deploy and CPU reload smoke of ablation-twins/. Re-entrant; a failed step stops.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/twin-mono.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "TWIN_MONO_STOPPED rc=$rc line=$LINENO"; fi' EXIT
(cd "$c" && python3 -B make_copies.py --check twin_mono_t4.py >/dev/null)
jq -e '.indices==[0]' "$w/human-correction-study/locks/meter-gpu-scope.json" >/dev/null
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$e/round-04p-paper:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
out="$c/twin-mono"; mkdir -p "$out"
if [[ ! -s "$out/actor-raw-T4/actor_run.json" ]]; then
  step TRAIN_TWIN_MONO
  "$e/runstage.bash" diverse-twin-mono-T4-actor train ./run_python.sh -B "$c/twin_mono_t4.py" train --task T4 --output "$out/actor-raw-T4"
fi
[[ -d "$out/actor-ready-T4" ]] || ./run_python.sh -B "$e/ablation-twins/canonical_deploy_twin.py" --raw "$out/actor-raw-T4" \
  --base "$e/round-06-spec/init/pretrained_model" --output "$out/actor-ready-T4"
[[ -s "$out/actor-ready-T4/cpu-smoke.json" ]] || ./run_python.sh -B "$e/ablation-twins/smoke_deploy_twin.py" \
  --raw "$out/actor-raw-T4/deploy/pretrained_model" --ready "$out/actor-ready-T4/deploy/pretrained_model" --base "$b0" \
  --episode "$e/round-04-acquisition/autonomous/train/T4/seed-4041" --frame 0 --output "$out/actor-ready-T4/cpu-smoke.json"
jq -e '.passed==true' "$out/actor-ready-T4/cpu-smoke.json" >/dev/null
step TWIN_MONO_READY "$(jq -c '{steps,task,optimizer_consumed_counts}' "$out/actor-raw-T4/actor_run.json")"
