#!/usr/bin/env bash
# One compute-heavy child, fail-closed restart, immutable per-label command.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
label="${1:?label}"; mode="${2:?sim or train}"; shift 2
[[ "$label" =~ ^[a-zA-Z0-9._-]+$ ]] && [[ "$mode" = sim || "$mode" = train ]] && (($# > 0)) || exit 2
prefix="$e/logs/$label"; source "$w/lab-env.bash"; if [[ "$mode" = train ]]; then source "$w/train-env.bash"; elif [[ -v CUDA_VISIBLE_DEVICES && -z "$CUDA_VISIBLE_DEVICES" ]]; then unset CUDA_VISIBLE_DEVICES; fi
cd "$p"; export PYTHONPATH="$p/vla_lab/scripts:$p/scripts" PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
exec 8>"$w/human-correction-study/locks/simulator.lock"; flock -x 8
(cd "$e"; sha256sum -c --quiet registration.sha256); (cd "$e/code"; sha256sum -c --quiet training-seal.sha256); sha256sum -c --quiet "$w/score-recovery-20261126/checkout/evaluation-fixtures.sha256"; sha256sum -c --quiet "$w/score-recovery-20261126/checkout/scene-fixtures.sha256"
printf -v command '%q ' "$mode" "$@"
[[ ! -e "$prefix-command.txt" || "$(cat "$prefix-command.txt")" = "$command" ]] || { echo "command mismatch $label"; exit 3; }
if [[ ! -f "$prefix-usage.json" ]]; then
  [[ ! -e "$prefix.log" ]] || { echo "unsealed previous stage $label"; exit 3; }
  [[ "$(df --output=avail -B1 "$e"|tail -1)" -gt 18000000000 ]]
  printf '%s\n' "$command" >"$prefix-command.txt"; echo "START $label $(date -Is)" | tee -a "$e/logs/stage-events.log"
  ./run_python.sh vla_lab/scripts/meter_human_study.py --prefix "$prefix" -- "$@" >"$prefix.log" 2>&1 || { echo "STOP $label $(date -Is)" | tee -a "$e/logs/stage-events.log"; exit 4; }
fi
test -s "$prefix-command.txt"; jq -e '.exit_code==0 and .error==null and .samples>0 and .device_peak_mib<=15000' "$prefix-usage.json" >/dev/null
if [[ "$mode" = sim && ( "$label" == repair-* || "$label" == registered-residual-* ) ]]; then
  argv=("$@"); par=; dest=
  for ((i=0;i<${#argv[@]}-1;i++)); do
    case "${argv[i]}" in --parent) par="${argv[i+1]}";; --output) dest="${argv[i+1]}";; esac
  done
  [[ -n "$par" && -n "$dest" ]] || exit 5
  task="$(basename "$(dirname "$par")")"; seed="$(basename "$par")"; saved="$dest/train/$task/$seed"
  # Isaac's native shutdown may return 0 after a Python exception. An exit code alone never authenticates a repair.
  [[ -s "$saved/manifest.json" && -s "$saved/execution.npz" && -s "$saved/terminal_observation.npz" && ! -e "$saved/error.json" ]] || { echo "INCOMPLETE_ARTIFACT $label $(date -Is)" | tee -a "$e/logs/stage-events.log"; exit 5; }
fi
echo "VERIFIED $label $(date -Is)" | tee -a "$e/logs/stage-events.log"
