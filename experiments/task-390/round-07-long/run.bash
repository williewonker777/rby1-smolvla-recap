#!/usr/bin/env bash
# Round07-long (TASK-390, Claude, delegated diagnostic; never a selection or promotion input): T3 specialist with 3x the
# updates (actor_long.py) -> canonical deploy -> CPU reload smoke -> the Round07 in-distribution check (TRAIN scenes
# 4040-4049 x repeats 0,1, Round06 noise seeds) -> report against B0 and the 1x specialist on the same episodes.
# Waits until the Round07 CFG check has ended and the Round06-N50 development screen has a result (the user asked for
# that screen); every GPU stage goes through runstage.bash. Re-entrant: finished steps are skipped.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
exec 9>"$c/run.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "LONG_STOPPED rc=$rc line=$LINENO"; fi' EXIT
until grep -qE ' (CFG_DONE|CFG_STOPPED)' "$e/round-07-indist/supervisor.log" 2>/dev/null \
   && grep -qE ' (DEVELOPMENT_PASSED|DEVELOPMENT_NOT_PASSED|CHAIN_STOPPED)' "$e/round06n50-supervisor.log" 2>/dev/null; do sleep 60; done
step LONG_START
source "$w/lab-env.bash"; cd "$p"
export PYTHONPATH="$c:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
(cd "$c" && python3 -B make_actor.py --check >/dev/null)
task=T3
if [[ ! -s "$c/actor-raw-$task/actor_run.json" ]]; then
  step TRAIN_LONG_$task
  "$e/runstage.bash" "round07long-$task-actor" train ./run_python.sh -B "$c/actor_long.py" train --task "$task"
fi
if [[ ! -d "$c/actor-ready-$task" ]]; then
  step CANONICAL_DEPLOY_$task
  CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$e/code/canonical_deploy.py" --raw "$c/actor-raw-$task" \
    --base "$e/round-06-spec/init/pretrained_model" --output "$c/actor-ready-$task"
fi
if [[ ! -s "$c/actor-ready-$task/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE_$task
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 ./run_python.sh -B "$e/code/smoke_deploy.py" --raw "$c/actor-raw-$task/deploy/pretrained_model" \
    --ready "$c/actor-ready-$task/deploy/pretrained_model" --base "$b0" \
    --episode "$e/round-04-acquisition/autonomous/train/$task/seed-4041" --frame 0 --output "$c/actor-ready-$task/cpu-smoke.json"
fi
jq -e '.passed==true' "$c/actor-ready-$task/cpu-smoke.json" >/dev/null
step LONG_READY "$(jq -c '{steps,task,optimizer_consumed_counts}' "$c/actor-raw-$task/actor_run.json")"
SEEDS=(4040 4041 4042 4043 4044 4045 4046 4047 4048 4049); REPEATS=(0 1)
complete() { find "$c/autonomous" -path "*/train/$1/seed-*" -name manifest.json 2>/dev/null | grep -v '\.pending/' | wc -l; }
for attempt in 1 2 3; do
  (( $(complete "$task") == ${#SEEDS[@]} * ${#REPEATS[@]} )) && break
  step LONG_COLLECT "$task" "attempt=$attempt" "complete=$(complete "$task")"
  if "$e/runstage.bash" "round07long-indist-$task-a$attempt" sim bash "$e/round-06-repeat/collect_repeats.sh" \
       --policy-path "$c/actor-ready-$task/deploy/pretrained_model" --task "$task" --output "$c/autonomous" \
       --seeds "${SEEDS[@]}" --repeats "${REPEATS[@]}" --device cuda:0 --n-action-steps 50; then
    continue
  fi
  step LONG_COLLECT_ATTEMPT_FAILED "$task" "attempt=$attempt"
  while IFS= read -r pend; do
    dest="$c/interrupted/$(date +%Y%m%dT%H%M%S)/$(realpath --relative-to="$c/autonomous" "$pend")"
    mkdir -p "$(dirname "$dest")"; mv "$pend" "$dest"; step LONG_MOVED_INTERRUPTED "$dest"
  done < <(find "$c/autonomous" -type d -name 'seed-*.pending' -path "*/train/$task/*")
done
n="$(complete "$task")"; (( n == ${#SEEDS[@]} * ${#REPEATS[@]} )) || { step LONG_COLLECT_INCOMPLETE "$task" "$n"; exit 6; }
python3 -B - "$c" "$e" <<'PY' | tee -a "$c/supervisor.log"
import json, sys
from pathlib import Path
c, e = Path(sys.argv[1]), Path(sys.argv[2])
def ok(root, r, s):
    return bool(json.loads((root / f"r{r}/train/T3/seed-{s}/manifest.json").read_text())["success_original"])
keys = [(s, r) for s in range(4040, 4050) for r in (0, 1)]
res = {name: sum(ok(root, r, s) for s, r in keys) for name, root in
       (("long3x", c / "autonomous"), ("spec1x", e / "round-07-indist/autonomous"), ("b0", e / "round-06-repeat/autonomous"))}
res["long3x_only_vs_b0"] = sum(ok(c / "autonomous", r, s) and not ok(e / "round-06-repeat/autonomous", r, s) for s, r in keys)
res["b0_only_vs_long3x"] = sum(ok(e / "round-06-repeat/autonomous", r, s) and not ok(c / "autonomous", r, s) for s, r in keys)
res["per_scene_long3x"] = {s: [int(ok(c / "autonomous", r, s)) for r in (0, 1)] for s in range(4040, 4050)}
(c / "report.json").write_text(json.dumps(res, indent=1))
print("LONG_REPORT", json.dumps(res))
PY
step LONG_DONE
