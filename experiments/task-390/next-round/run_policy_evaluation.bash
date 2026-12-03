#!/usr/bin/env bash
set -euo pipefail
n="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$n")"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
cd "$p"
source "$w/lab-env.bash"; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$n/code:$e/code:$p/vla_lab/scripts:$p/scripts"
test -s "$n/candidate-lineage-attestation.json"
(cd "$n"; sha256sum --quiet -c round2-source-seal.sha256)
prog="$n/code/eval_round2.py"
if [[ ! -s "$n/plan.json" ]]; then
 ./run_python.sh "$prog" predeclare --candidate "$n/specialist-ready/deploy/pretrained_model" --r1 "$w/runs/recap-pair/R1/deploy/pretrained_model" --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" --lineage "$n/candidate-lineage-attestation.json"
fi
./run_python.sh "$prog" run --runner "$e/runstage.bash" --workdir "$p"
./run_python.sh "$prog" verify-result
