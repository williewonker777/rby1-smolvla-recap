#!/usr/bin/env bash
# Label variants (code/label_variants.py) and their action effect (code/label_action_effect.py), CPU, nice.
# Output: diagnostics/label-variants/ (or $LABEL_VARIANTS_DIR; optional variant names as arguments). TASK-390, Claude.
set -euo pipefail
e="<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations"; w="<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap"; d="${LABEL_VARIANTS_DIR:-$e/diagnostics/label-variants}"
source "$w/lab-env.bash"; cd "$w/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$e/code:$e/round-04p-paper:$e/round-04q-smooth:$w/lightwheel_rby1_transfer/vla_lab/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
[[ -d "$d" ]] || nice -n 10 ./run_python.sh -B "$e/code/label_variants.py" "$d" "$@"
extra=(); (($#)) || extra=("$e/round-04p-paper/value/value-labels.npz")
for f in "$d"/*.npz "${extra[@]}"; do
  name="$(basename "$f" .npz)"; [[ "$name" == value-labels ]] && name=round04p
  out="$d/effect-$name.json"; [[ -s "$out" ]] && continue
  nice -n 10 ./run_python.sh -B "$e/code/label_action_effect.py" --corpus "$e/round-04-training/corpus.json" --labels "$f" \
    --features "$e/round-04p-paper/vla-features" --b0 "$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model" --output "$out" \
    | grep LABEL_ACTION_EFFECT | sed "s/^/$name /"
done
echo LABEL_VARIANTS_FINISHED
