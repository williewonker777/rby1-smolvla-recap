#!/usr/bin/env bash
# Diverse-T4 test chain (TASK-390, Claude, 2026-12-03; user "이 논문이 효과가 있다는게 궁금한데 하나의 작업에 대해서 다양한
# 모션 동작으로 데이터를 쌓아서 확인해봐"). Design and analysis: PROTOCOL.md (fixed before any production diverse rollout).
#  1. collection: B0 through TimeWarp on T4 TRAIN scenes 4000-4039, repeats 10-15 = speeds 0.5 0.63 0.8 1.25 1.6 2.0 (240)
#  2. corpus (Round13b-T4 corpus + the 240) -> copies -> features (GPU 0) -> critic -> Monte Carlo labels (Round13b rules)
#  3. recap-div (GPU 0) and twin-div (GPU 1) on the same frames, then canonical deploy and CPU reload smoke
#  4. test: the five arms of arms.py on fresh T4 seeds 9700-9799 (eval.bash) -> report.py -> DIVERSE_DONE
# Re-entrant; a failed step stops (DIVERSE_STOPPED); every simulator/GPU-0 stage goes through runstage.bash.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "DIVERSE_STOPPED rc=$rc line=$LINENO"; fi' EXIT
grep -q ' PILOT_DONE' "$c/supervisor.log"
(cd "$c" && python3 -B make_collector.py --check >/dev/null && python3 -B -I test_timewarp.py >/dev/null)
jq -e '.indices==[0]' "$w/human-correction-study/locks/meter-gpu-scope.json" >/dev/null
step CHAIN_START
SEEDS=($(seq 4000 4039)); N=$(( ${#SEEDS[@]} * 6 ))
cd "$p"
complete() { find "$c/autonomous" -name manifest.json -path "*/train/T4/seed-*" 2>/dev/null | grep -v '\.pending/' | wc -l; }
for attempt in 1 2 3; do
  (( $(complete) == N )) && break
  step COLLECT "attempt=$attempt" "complete=$(complete)"
  if "$e/runstage.bash" "diverse-collect-T4-a$attempt" sim bash "$c/collect_diverse.sh" --policy-path "$b0" --task T4 \
       --output "$c/autonomous" --seeds "${SEEDS[@]}" --repeats 10 11 12 13 14 15 --device cuda:0 --n-action-steps 50; then
    continue
  fi
  step COLLECT_ATTEMPT_FAILED "attempt=$attempt"
  while IFS= read -r pend; do
    dest="$c/interrupted/$(date +%Y%m%dT%H%M%S)/$(realpath --relative-to="$c/autonomous" "$pend")"
    mkdir -p "$(dirname "$dest")"; mv "$pend" "$dest"; step MOVED_INTERRUPTED "$dest"
  done < <(find "$c/autonomous" -type d -name 'seed-*.pending' -path "*/train/T4/*")
done
(( $(complete) == N )) || { step COLLECT_INCOMPLETE "$(complete)"; exit 6; }
step COLLECTED "$(cat "$c"/autonomous/r*/train/T4/seed-*/manifest.json | jq -sc 'group_by(.behavior_perturbation.speed)|map({speed:.[0].behavior_perturbation.speed,n:length,successes:(map(select(.success_original))|length),median_steps:(map(select(.success_original)|.executed_actions)|sort|if length>0 then .[length/2|floor] else null end)})')"

source "$w/lab-env.bash"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$e/round-04p-paper:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
if [[ ! -s "$c/corpus.json" ]]; then
  step BUILD_CORPUS
  py "$c/build_corpus.py" 2>&1 | tee "$c/build-corpus.log"
fi
jq -e '.production_complete==true' "$c/corpus.json" >/dev/null
cs="$(sha256sum "$c/corpus.json" | cut -d' ' -f1)"
step CORPUS "$cs" "$(jq -c .summary "$c/corpus.json")"
if [[ ! -s "$c/actor_div_t4.py" ]]; then
  step MAKE_COPIES
  (cd "$c" && python3 -B make_round_copies.py "$cs")
fi
(cd "$c" && python3 -B make_round_copies.py "$cs" --check >/dev/null)
if [[ ! -e "$c/vla-features.done" ]]; then
  step LINK_FEATURES
  py "$c/link_features.py"
  step VLA_FEATURES
  "$e/runstage.bash" diverse-vla-features train ./run_python.sh -B "$c/vla_features.py" --device cuda --batch 64
  [[ "$(find "$c/vla-features" -maxdepth 1 -regextype posix-extended -regex '.*/[0-9a-f]{32}\.npz' | wc -l)" == "$(jq '.episodes|length' "$c/corpus.json")" ]]
  touch "$c/vla-features.done"
fi
if [[ ! -s "$c/value/value-report.json" ]]; then
  step VALUE_FIT
  py "$c/value_fit.py" fit 2>&1 | tee "$c/value-fit.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$c/value/value-report.json" >/dev/null; then
  step VALUE_GATE_FAILED "$(jq -c .checks "$c/value/value-report.json")"; exit 10
fi
if [[ ! -s "$c/labels/value-report.json" ]]; then
  step LABELS "n_step=100000"
  py "$c/test_smooth_labels.py"
  py "$c/smooth_labels.py" --n-step 100000 2>&1 | tee "$c/labels.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64 and .n_step==100000' "$c/labels/value-report.json" >/dev/null; then
  step LABEL_GATE_FAILED "$(jq -c .checks "$c/labels/value-report.json")"; exit 10
fi
step LABELS_READY "$(jq -c '{n:.n_step,T4_threshold:.thresholds.T4,shares:.positive_set_shares,sha:.labels_sha256}' "$c/labels/value-report.json")"
step LABEL_BY_SPEED "$(py "$c/label_by_speed.py")"

lane0() { [[ -s "$c/recap-div/actor-raw-T4/actor_run.json" ]] || "$e/runstage.bash" diverse-recap-div-T4-actor train ./run_python.sh -B "$c/actor_div_t4.py" train --task T4 --output "$c/recap-div/actor-raw-T4"; }
lane1() { [[ -s "$c/twin-div/actor-raw-T4/actor_run.json" ]] || bash "$e/round-06-n50/runstage_gpu1.bash" diverse-twin-div-T4-actor ./run_python.sh -B "$c/twin_div_t4.py" train --task T4 --output "$c/twin-div/actor-raw-T4"; }
mkdir -p "$c/recap-div" "$c/twin-div"
step TRAINING
lane0 & p0=$!; lane1 & p1=$!
rc=0; wait "$p0" || rc=$?; wait "$p1" || rc=$?
((rc == 0)) || { step TRAINING_FAILED "rc=$rc"; exit "$rc"; }
if [[ ! -d "$c/recap-div/actor-ready-T4" ]]; then
  py "$e/code/canonical_deploy.py" --raw "$c/recap-div/actor-raw-T4" --base "$e/round-06-spec/init/pretrained_model" --output "$c/recap-div/actor-ready-T4"
fi
[[ -s "$c/recap-div/actor-ready-T4/cpu-smoke.json" ]] || py "$e/code/smoke_deploy.py" --raw "$c/recap-div/actor-raw-T4/deploy/pretrained_model" \
  --ready "$c/recap-div/actor-ready-T4/deploy/pretrained_model" --base "$b0" \
  --episode "$e/round-04-acquisition/autonomous/train/T4/seed-4041" --frame 0 --output "$c/recap-div/actor-ready-T4/cpu-smoke.json"
if [[ ! -d "$c/twin-div/actor-ready-T4" ]]; then
  py "$e/ablation-twins/canonical_deploy_twin.py" --raw "$c/twin-div/actor-raw-T4" --base "$e/round-06-spec/init/pretrained_model" --output "$c/twin-div/actor-ready-T4"
fi
[[ -s "$c/twin-div/actor-ready-T4/cpu-smoke.json" ]] || py "$e/ablation-twins/smoke_deploy_twin.py" --raw "$c/twin-div/actor-raw-T4/deploy/pretrained_model" \
  --ready "$c/twin-div/actor-ready-T4/deploy/pretrained_model" --base "$b0" \
  --episode "$e/round-04-acquisition/autonomous/train/T4/seed-4041" --frame 0 --output "$c/twin-div/actor-ready-T4/cpu-smoke.json"
for arm in recap-div twin-div; do
  jq -e '.passed==true' "$c/$arm/actor-ready-T4/cpu-smoke.json" >/dev/null
  step "READY_$arm" "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/$arm/actor-raw-T4/actor_run.json")"
done
until grep -q ' TWIN_MONO_READY' "$c/supervisor.log"; do
  grep -q ' TWIN_MONO_STOPPED' "$c/supervisor.log" && { step TWIN_MONO_MISSING; exit 7; }
  sleep 60
done
step TEST
bash "$c/eval.bash"
step DIVERSE_DONE "$(jq -c '{primary,per_arm:(.per_arm|map_values({successes,mean_steps,median:.success_steps.median}))}' "$c/diverse-report.json")"
