#!/usr/bin/env bash
# Run only on a course-configured workstation. By default this runs collection and export.
# With MIXED_ROOT set, reuse the exact archived source episodes without starting Isaac.
set -euo pipefail
S=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${COURSE_DIR:?Set COURSE_DIR to the course checkout}"
: "${DATA_DIR:?Set DATA_DIR to an absolute output directory}"
[[ "$DATA_DIR" = /* && "$DATA_DIR" != *:* ]] || exit 2
DSET="$DATA_DIR/RBY1-T1-T10-ORACLE500-VIEW"
REPO_ID=local/RBY1-T1-T10-ORACLE500-VIEW
cd -- "$COURSE_DIR"
[[ ! -e "$DSET" ]] || { echo "View already exists: $DSET" >&2; exit 2; }

spec=()
if [[ -n ${MIXED_ROOT:-} ]]; then
    [[ "$MIXED_ROOT" = /* && "$MIXED_ROOT" != *:* && -f "$MIXED_ROOT/meta/info.json" ]]
    indexes=()
    for n in {1..10}; do indexes+=("$(python3 "$S/tools/verify_oracle.py" "$DATA_DIR" "T$n" --spec mixed)"); done
    CSV=$(IFS=,; echo "${indexes[*]}")
    spec+=("$MIXED_ROOT:$CSV")
else
    for n in {1..10}; do
        root="$DATA_DIR/T$n/oracle"
        ./vla_lab/collect_oracle.sh --task "T$n" --num-demos 50 --seed-start 0 --max-attempts 150 --output "$root"
        order=$(python3 "$S/tools/verify_oracle.py" "$DATA_DIR" "T$n")
        ./export_dataset.sh --output "$root" --format rby1 --validate
        spec+=("$root:$order")
    done
fi
HF_HUB_OFFLINE=1 ./run_python.sh "$S/tools/t408_build_view.py" "$DSET" "$REPO_ID" "${spec[@]}"
./run_python.sh "$S/tools/verify_view.py" "$DSET" "$PWD/selected_tasks.csv"
