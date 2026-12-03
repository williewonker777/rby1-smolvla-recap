#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$s")"
(cd "$s"; sha256sum --quiet -c registrations/drawer-contact-witness.sha256)
out="$s/train-diagnostics/drawer-contact-replay.json"
"$e/runstage.bash" diagnose-followup-drawer-contact-4025 sim ./run_python.sh "$s/code/iter_recap_contact_witness.py" --parent "$s/repairs/t4-partial-pull-4025/train/T4/seed-4025" --output "$out"
test -s "$out"; jq -c '{kind,keys:keys,alignment,pass:.aligned,rows:(.frames|length)}' "$out"
