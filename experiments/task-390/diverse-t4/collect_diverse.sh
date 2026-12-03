#!/usr/bin/env bash
# Completion-receipt wrapper for collect_diverse.py (diverse-t4 copy of round-06-repeat/collect_repeats.sh) (copy of vla_lab/collect_recap_rollouts.sh; only the script
# path changes). Isaac fast shutdown can exit(0) with an exception pending; require the private receipt too.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
p="$(realpath -e "$here/../../../workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer")"
export PYTHONPATH="$p/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}"
RECAP_COMPLETION_RECEIPT="$(mktemp "${TMPDIR:-/tmp}/recap-completion.XXXXXXXX")"
export RECAP_COMPLETION_RECEIPT
trap 'rm -f -- "$RECAP_COMPLETION_RECEIPT"' EXIT
status=0
"$p/run_python.sh" -B "$here/collect_diverse.py" "$@" || status=$?
if [[ "$status" -ne 0 ]]; then
    exit "$status"
fi
if [[ "$(cat -- "$RECAP_COMPLETION_RECEIPT")" != "completed" ]]; then
    echo "RECAP_COLLECTION_FAILED: subprocess exited without completing all requested episodes" >&2
    exit 1
fi
