#!/usr/bin/env bash
# After the 14:27 page-cache stop: finalize the already-audited 28 replays only (no new physics), then
# continue the unchanged Round04 chain (it skips acquisition/replays whose outputs exist).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; here="$e/round-04-replays"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
if [[ ! -s "$here/repair-index.json" ]]; then
  (
    source "$w/lab-env.bash"; cd "$p"
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export PYTHONPATH="$here:$e/round-03-evaluation:$e/round-03-training:$e/round-04-acquisition:$e/next-round/code:$e/followup/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
    exec 9>"$here/repairs.lock"; flock -n 9
    printf '%s REPLAY_FINALIZE_ONLY\n' "$(date -Is)" | tee -a "$e/round04-supervisor.log"
    ./run_python.sh -B "$here/repair.py" finalize
  )
fi
exec bash "$e/continue-round04.bash"
