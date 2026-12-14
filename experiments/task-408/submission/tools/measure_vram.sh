#!/usr/bin/env bash
# Usage: measure_vram.sh <physical GPU index or UUID> <new.csv> -- <command...>
# Reserve the device first; reported peak includes every process on the physical GPU.
set -euo pipefail
[[ $# -ge 4 && "$3" == -- ]] || { echo "Usage: $0 <GPU> <new.csv> -- <command...>" >&2; exit 2; }
gpu=$1; csv=$2; shift 3
(set -o noclobber; printf 'timestamp,memory_used_MiB\n' > "$csv")
nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits >> "$csv"
nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 100 >> "$csv" &
monitor=$!
cleanup() {
    kill "$monitor" 2>/dev/null || :
    wait "$monitor" 2>/dev/null || :
}
trap cleanup EXIT
set +e
CUDA_VISIBLE_DEVICES="$gpu" "$@"
rc=$?
set -e
if ! kill -0 "$monitor" 2>/dev/null; then
    echo "nvidia-smi sampler ended prematurely; peak is invalid." >&2
    (( rc != 0 )) || rc=1
else
    cleanup
    trap - EXIT
    awk -F, 'NR>1 && $2 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ {
        n++; if ($2+0 > peak) peak=$2+0
    }
    END { if (!n) exit 1; printf "nvidia-smi peak (sampled): %d MiB (%.2f GiB); samples: %d\n", peak, peak/1024, n }' "$csv"
fi
exit "$rc"
