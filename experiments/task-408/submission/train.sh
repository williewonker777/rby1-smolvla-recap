#!/usr/bin/env bash
# Start every arm from lerobot/smolvla_base. Usage: train.sh [steps [fp32|bf16]].
set -euo pipefail
S=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${COURSE_DIR:?Set COURSE_DIR to the course checkout}"
: "${DATA_DIR:?Set DATA_DIR to the training data parent}"
: "${RUN_DIR:?Set RUN_DIR to an absolute, new training output path}"
steps=${1:-200000}
precision=${2:-fp32}
case "$steps" in
    25000|50000) save=5000 ;;
    100000) save=10000 ;;
    200000) save=20000 ;;
    *) echo "Unsupported steps: $steps" >&2; exit 2 ;;
esac
[[ "$DATA_DIR" = /* && "$RUN_DIR" = /* && ! -e "$RUN_DIR" ]] || exit 2
cd -- "$COURSE_DIR"
export VLA_DATASET_ROOT="$DATA_DIR/RBY1-T1-T10-ORACLE500-VIEW"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
./run_python.sh "$S/tools/verify_view.py" "$VLA_DATASET_ROOT" "$PWD/selected_tasks.csv"
common=(
    --dataset.repo_id=local/RBY1-T1-T10-ORACLE500-VIEW
    --output_dir="$RUN_DIR" --steps="$steps" --policy.scheduler_decay_steps="$steps"
    --save_freq="$save" --num_workers=2 --seed=1000
)
case "$precision" in
    fp32)
        exec ./run_python.sh "$S/tools/t408_train_fp32.py" --max-vram-gb 7.5 -- \
            --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
            --dataset.root="$VLA_DATASET_ROOT" \
            --rename_map='{"observation.images.front":"observation.images.camera1","observation.images.left":"observation.images.camera2","observation.images.right":"observation.images.camera3"}' \
            --batch_size=16 --wandb.enable=false --log_freq=100 "${common[@]}"
        ;;
    bf16) exec ./vla_lab/train_smolvla.sh "${common[@]}" ;;
    *) echo "Unsupported precision: $precision" >&2; exit 2 ;;
esac
