#!/usr/bin/env bash
# TASK-390 ablation (Claude, 2026-12-02; user "그 비교 실험 진행해"): train the no-advantage-text twins of the publicly scored
# Round12 candidate's specialists, then score them on the same public seeds. Starts after the Round12 public score has a
# verdict (PUBLIC_PASSED or PUBLIC_NOT_PASSED; the simulator lock and GPU 1 memory are then free). 2026-12-02 17:12: the
# first launch also accepted CHAIN_STOPPED and started at 17:07 when the public T9 stage crashed; its two trainings were
# stopped within a minute (no output folder yet) and their labels are left unsealed, so a stage uses the next free label. Lanes (each the specialist's own GPU and worker count):
#   GPU 0 (runstage.bash): twin T10 (Round11 data) -> twin T3 (Round12 data)
#   GPU 1 (round-06-n50/runstage_gpu1.bash): twin T7 (Round11 data) -> twin T9 (Round12 data)
# then canonical deploy (canonical_deploy_twin.py) + CPU reload smoke (smoke_deploy_twin.py) per twin, then eval.bash.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/run.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "TWINS_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (PUBLIC_PASSED|PUBLIC_NOT_PASSED)' "$e/public-supervisor.log" 2>/dev/null; do sleep 60; done
step TWINS_START "$(grep -oE ' (PUBLIC_PASSED|PUBLIC_NOT_PASSED)' "$e/public-supervisor.log" | tail -1)"
(cd "$c" && python3 -B make_twins.py --check >/dev/null)
jq -e '.indices==[0]' "$w/human-correction-study/locks/meter-gpu-scope.json" >/dev/null
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$e/round-04p-paper:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
free_label() { local l="twin-$1-actor" k=1; while [[ -e "$e/logs/$l-command.txt" || -e "$e/logs/$l.log" ]]; do k=$((k + 1)); l="twin-$1-actor-a$k"; done; echo "$l"; }
lane0() {
  for t in T10 T3; do
    [[ -s "$c/actor-raw-$t/actor_run.json" ]] || "$e/runstage.bash" "$(free_label "$t")" train ./run_python.sh -B "$c/twin_${t,,}.py" train --task "$t" --output "$c/actor-raw-$t"
  done
}
lane1() {
  for t in T7 T9; do
    [[ -s "$c/actor-raw-$t/actor_run.json" ]] || bash "$e/round-06-n50/runstage_gpu1.bash" "$(free_label "$t")" ./run_python.sh -B "$c/twin_${t,,}.py" train --task "$t" --output "$c/actor-raw-$t"
  done
}
step TRAINING
lane0 & p0=$!; lane1 & p1=$!
rc=0; wait "$p0" || rc=$?; wait "$p1" || rc=$?
((rc == 0)) || { step TRAINING_FAILED "rc=$rc"; exit "$rc"; }
for t in T10 T3 T7 T9; do
  [[ -d "$c/actor-ready-$t" ]] || ./run_python.sh -B "$c/canonical_deploy_twin.py" --raw "$c/actor-raw-$t" --base "$e/round-06-spec/init/pretrained_model" --output "$c/actor-ready-$t"
  [[ -s "$c/actor-ready-$t/cpu-smoke.json" ]] || ./run_python.sh -B "$c/smoke_deploy_twin.py" --raw "$c/actor-raw-$t/deploy/pretrained_model" \
    --ready "$c/actor-ready-$t/deploy/pretrained_model" --base "$b0" --episode "$e/round-04-acquisition/autonomous/train/$t/seed-4041" \
    --frame 0 --output "$c/actor-ready-$t/cpu-smoke.json"
  jq -e '.passed==true' "$c/actor-ready-$t/cpu-smoke.json" >/dev/null
  step TWIN_READY "$t" "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/actor-raw-$t/actor_run.json")"
done
step TWINS_TRAINED
bash "$c/eval.bash"
