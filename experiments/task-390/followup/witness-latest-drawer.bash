#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$s")"
(cd "$s"; sha256sum -c --quiet registrations/latest-r3-drawer-witness.sha256)
out="$s/train-diagnostics/latest-r3-drawer-4030.json"
"$e/runstage.bash" diagnose-r3-drawer-witness-4030 sim ./run_python.sh "$s/code/iter_recap_latest_drawer_witness.py" --parent "$s/next-behavior/autonomous/train/T4/seed-4030" --output "$out"
test -s "$out"; jq -c '{status,frames:(.frames|length),new_training_labels,diagnostic_only,source_manifest_sha256}' "$out"
