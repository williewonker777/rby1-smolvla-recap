#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$s")"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
[[ "$#" -ge 1 ]]; exec 9>"$s/run.lock"; flock -n 9
source "$w/lab-env.bash"; cd "$p"
export OMP_NUM_THREADS=1 PYTHONPATH="$s/code:$e/code:$e/code/train-lib:$p/vla_lab/scripts:$p/scripts"
verify() { CUDA_VISIBLE_DEVICES="" ./run_python.sh "$s/code/qualify_repair.py" "$@"; }
for id in "$@"; do
    [[ "$id" =~ ^[a-z][a-z0-9-]{0,36}$ ]]
    verify verify "$id"
    plan="$s/registrations/$id.json"
    [[ ! -e "$s/audited/$id.json" ]] || { echo "ALREADY_AUDITED $id"; continue; }
    par="$(jq -er '.parent' "$plan")"; out="$(jq -er '.output' "$plan")"; collector="$(jq -er '.collector_source' "$plan")"
    "$e/runstage.bash" "repair-followup-$id" sim ./run_python.sh "$collector" --parent "$par" --output "$out"
    verify audit "$id"
done
echo "FOLLOWUP_PHYSICAL_TRIALS_COMPLETE $(date -Is)"
