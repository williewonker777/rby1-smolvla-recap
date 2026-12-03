#!/usr/bin/env bash
# Diagnostic controls (not candidates): the Round04b procedure from B0 with (a) oracle demos only (B0FT) and
# (b) oracle demos + verified recoveries only (B0COR, 0.95/0/0.05), each then 40 unassisted trials on the
# Round04b development seeds 9390-9393 so they pair with R7 14, R1 17, B0 23 there.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"; d="$e/round-04b-plain"; t4="$e/round-04-training"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
witness="$e/round-04-acquisition/autonomous/train/T1/seed-4041"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round04c-supervisor.log"; }
exec 9>"$c/controls.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
while pgrep -f '[c]ontinue-round04b.bash' >/dev/null; do sleep 30; done
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$d:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
declare -A weights=([b0ft]="1.0 0.0 0.0" [b0cor]="0.95 0.0 0.05")
for arm in b0ft b0cor; do
  if [[ ! -s "$c/$arm-raw/actor_run.json" ]]; then
    step "TRAIN_$arm ${weights[$arm]}"
    "$e/runstage.bash" "round04c-$arm" train ./run_python.sh -B "$d/specialist_plain.py" \
      --base "$b0" --replay "$hist" --corpus "$t4/corpus.json" --labels "$t4/value/value-labels.npz" \
      --value-report "$t4/value/value-report.json" --output "$c/$arm-raw" \
      --steps 1500 --warmup 100 --lr 8e-6 --weights ${weights[$arm]}
  fi
  [[ -s "$c/$arm-smoke.json" ]] || ./run_python.sh -B "$d/smoke_plain.py" --ready "$c/$arm-raw/deploy/pretrained_model" \
    --base "$b0" --episode "$witness" --frame 0 --output "$c/$arm-smoke.json"
  jq -e '.passed==true' "$c/$arm-smoke.json" >/dev/null
done
for arm in b0ft b0cor; do
  for i in 1 2 3 4 5 6 7 8 9 10; do
    task="T$i"; label="eval-round4c-development-$arm-$task"
    if [[ -s "$c/development/$arm/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
    "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
      --seeds-dir "$d/development-seeds" --episodes 4 --policy-path "$c/$arm-raw/deploy/pretrained_model" \
      --output "$c/development/$arm" --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
    jq -c --arg a "$arm" '{arm:$a,task:.task,successes:.successes,episodes:.episodes}' "$c/development/$arm/$task/summary.json"
  done
  step "CONTROL_TOTAL $arm $(jq -s 'map(.successes)|add' "$c"/development/$arm/T*/summary.json)"
done
