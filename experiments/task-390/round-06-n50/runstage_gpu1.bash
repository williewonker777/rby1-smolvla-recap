#!/usr/bin/env bash
# GPU-1 (RTX 5070) training-stage runner for the Round06-N50 control (TASK-390, Claude; user request 2026-11-30:
# run the control on the other GPU beside Round06). Copy of ../runstage.bash for train mode with three changes:
# its own lock (human-correction-study/locks/gpu1.lock instead of simulator.lock, so it runs beside GPU-0 stages),
# CUDA_VISIBLE_DEVICES=1, and a meter scoped to GPU 1 (METER_GPU_INDICES=1; the 15,000 MiB guard then applies to
# GPU 1 alone, see vla_lab/scripts/meter_human_study.py). Same integrity checks, immutable per-label command,
# disk reserve, START/STOP/VERIFIED lines and receipt checks.
# Usage: runstage_gpu1.bash LABEL COMMAND...
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
label="${1:?label}"; shift
[[ "$label" =~ ^[a-zA-Z0-9._-]+$ ]] && (($# > 0)) || exit 2
prefix="$e/logs/$label"; source "$w/lab-env.bash"; source "$w/train-env.bash"
export CUDA_VISIBLE_DEVICES=1 METER_GPU_INDICES=1
cd "$p"; export PYTHONPATH="$p/vla_lab/scripts:$p/scripts" PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
exec 8>"$w/human-correction-study/locks/gpu1.lock"; flock -x 8
(cd "$e"; sha256sum -c --quiet registration.sha256); (cd "$e/code"; sha256sum -c --quiet training-seal.sha256); sha256sum -c --quiet "$w/score-recovery-20261126/checkout/evaluation-fixtures.sha256"; sha256sum -c --quiet "$w/score-recovery-20261126/checkout/scene-fixtures.sha256"
printf -v command '%q ' train-gpu1 "$@"
[[ ! -e "$prefix-command.txt" || "$(cat "$prefix-command.txt")" = "$command" ]] || { echo "command mismatch $label"; exit 3; }
if [[ ! -f "$prefix-usage.json" ]]; then
  [[ ! -e "$prefix.log" ]] || { echo "unsealed previous stage $label"; exit 3; }
  [[ "$(df --output=avail -B1 "$e"|tail -1)" -gt 18000000000 ]]
  printf '%s\n' "$command" >"$prefix-command.txt"; echo "START $label $(date -Is)" | tee -a "$e/logs/stage-events.log"
  ./run_python.sh vla_lab/scripts/meter_human_study.py --prefix "$prefix" -- "$@" >"$prefix.log" 2>&1 || { echo "STOP $label $(date -Is)" | tee -a "$e/logs/stage-events.log"; exit 4; }
fi
test -s "$prefix-command.txt"; jq -e '.exit_code==0 and .error==null and .samples>0 and .device_peak_mib<=15000 and .gpu_scope==["1"]' "$prefix-usage.json" >/dev/null
echo "VERIFIED $label $(date -Is)" | tee -a "$e/logs/stage-events.log"
