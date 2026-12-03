#!/usr/bin/env bash
# Wait for the real isolated acquisition, then replay and build only verified TRAIN data.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
a="$e/round-03-acquisition"; q="$e/round-03-repairs"; t="$e/round-03-training"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$e/round03-physical-supervisor.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED round03-physical rc=$rc line=$LINENO"; fi' EXIT

acquisition_active() {
  if tmux has-session -t '=task390-round03-train-acquisition' 2>/dev/null; then return 0; fi
  python3 - "$a" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1])
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        args = (proc/"cmdline").read_bytes().split(b"\0")
    except OSError:
        continue
    if ((str(root/"acquire.py").encode() in args and (b"run" in args or b"finalize" in args))
        or (str(root/"autonomous").encode() in args and
            any(arg.endswith(b"/collect_recap_rollouts.py") for arg in args))
        or any(arg.startswith(b"explorerecap-round03-r4-") for arg in args)):
        raise SystemExit(0)
raise SystemExit(1)
PY
}

step AWAIT_ACTUAL_R4_TRAIN_COLLECTION
while acquisition_active; do sleep 60; done
if [[ ! -s "$a/full-train-cohort.json" ]]; then
  step ACQUISITION_HAS_NO_COMPLETE_COHORT_DO_NOT_REPLAY
  exit 3
fi
step VERIFY_ALL_FIFTY_PHYSICAL_TRAIN_PARENTS_BEFORE_REPAIR
bash "$q/run.bash" --check-only
step REPLAY_REGISTERED_R4_FAILED_TRAIN_PARENTS
bash "$q/run.bash"
if ! jq -e '.complete==true and .corrected_successes>0' "$q/repair-index.json" >/dev/null; then
  step NO_TRUE_PHYSICAL_RECOVERY_NO_CORPUS_OR_TRAINING
  exit 10
fi
step CONSTRUCT_BOUND_CUMULATIVE_TRAIN_CORPUS
cd "$p"
source "$w/lab-env.bash"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$t:$a:$e/next-round/code:$e/code/train-lib:$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[[ -s "$t/corpus.json" ]] || ./run_python.sh -B "$t/build_corpus.py"
step SEALED_PHYSICAL_TRAIN_DATA_NO_AUTOMATIC_OPTIMIZER_OR_POLICY_EVAL
