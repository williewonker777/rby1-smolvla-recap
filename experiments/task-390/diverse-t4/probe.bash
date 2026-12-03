#!/usr/bin/env bash
# Diverse-T4 speed probe launcher (PROTOCOL-addendum-1.md): waits until run.bash reaches TEST (all five arms ready), then runs
# probe_speed.py on CPU at nice 10 and logs PROBE_DONE with its summary. TASK-390, Claude, 2026-12-03.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
until grep -q ' TEST$' "$c/supervisor.log"; do grep -q ' DIVERSE_STOPPED' "$c/supervisor.log" && exit 1; sleep 60; done
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$p/vla_lab/scripts:$p/scripts" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
step PROBE_START
[[ -s "$c/probe-speed.json" ]] || nice -n 10 ./run_python.sh -B "$c/probe_speed.py" --episodes 16 --output "$c/probe-speed.json" > "$c/probe-speed.log" 2>&1
step PROBE_DONE "$(jq -c '.summary|{positive_over_negative,recap_div_positive_over_twin_div,mean_speed}' "$c/probe-speed.json")"
