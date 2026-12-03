#!/usr/bin/env bash
set -eu
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while true; do
 python3 "$e/code/live_status.py" > "$e/STATUS.md.tmp" && mv "$e/STATUS.md.tmp" "$e/STATUS.md"
 if ! tmux has-session -t '=task390-recap-round01' 2>/dev/null; then break; fi
 sleep 45
done
