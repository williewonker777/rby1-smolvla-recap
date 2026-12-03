#!/usr/bin/env bash
# Read-only wait until the actual official supervisor ends; no speculative simulation.
set -euo pipefail
diag="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
n="$(dirname "$diag")"; e="$(dirname "$n")"; s="$e/followup"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"
p="$w/lightwheel_rby1_transfer"
source "$w/lab-env.bash"
cd "$p"
export PYTHONPATH="$n/code:$s/code:$e/code:$e/code/train-lib:$p/vla_lab/scripts:$p/scripts" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1

step() { printf '%s %s\n' "$(date -Is)" "$*"; }
lanes=("latest-t9-grid-pilot:T9:4034:repair-latest-t9-grid-4034" "latest-t7-bowl-pilot:T7:4032:repair-latest-t7-bowl-4032")

cpu() {
  CUDA_VISIBLE_DEVICES="" ./run_python.sh -B - "$1" "$2" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import pilot
pilot.read_registration()
if sys.argv[2]=="status":
    print("ACTIVE" if pilot.official_active() else "TERMINAL")
elif sys.argv[2]=="gate":
    import eval_round2 as ev
    print(pilot.scientific_gate(ev, pilot.official_active))
else:
    raise SystemExit("Unsupported CPU check")
PY
}

# This option tests locked source inputs and real liveness but has no side effects.
if [[ "${1:-}" == "--check-only" ]]; then
  for lane in "${lanes[@]}"; do cpu "$diag/${lane%%:*}" status; done
  exit 0
fi
[[ $# == 0 ]]
exec 9>"$diag/grid-pilots-after-rejection.lock"; flock -n 9
first="$diag/latest-t9-grid-pilot"
step AWAITING_ACTUAL_ROUND02_EVALUATOR_TERMINAL
while [[ "$(cpu "$first" status)" == ACTIVE ]]; do sleep 60; done
if ! cpu "$first" gate; then
  step NO_VERIFIED_SCIENTIFIC_REJECTION_NO_PILOT_STARTED
  exit 3
fi
step INDEPENDENTLY_REPRODUCED_REJECTION
for lane in "${lanes[@]}"; do
  IFS=: read -r folder task seed label <<< "$lane"
  d="$diag/$folder"
  cpu "$d" gate  # Before the meter, in addition to the collector's own gate.
  if [[ -s "$d/physical-audit.json" ]]; then
    step ALREADY_AUDITED "$task" "$seed"
    continue
  fi
  parent="$s/next-behavior/autonomous/train/$task/seed-$seed"
  step START_SINGLE_REGISTERED_PILOT "$task" "$seed"
  "$e/runstage.bash" "$label" sim ./run_python.sh "$d/pilot.py" run --parent "$parent" --output "$d/repairs"
  CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$d/pilot.py" audit
  test -s "$d/physical-audit.json"
  step AUDITED_TRAIN_ONLY_PILOT "$task" "$seed"
done
step COMPLETE_INDEPENDENT_PILOTS_NO_AUTO_TRAINING_OR_PROMOTION
