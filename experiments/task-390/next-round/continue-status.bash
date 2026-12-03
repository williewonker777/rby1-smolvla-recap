#!/usr/bin/env bash
set -eu
n="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$n")"
# The current monitor owns the same user-facing file until R01 finishes.
while tmux has-session -t '=task390-status' 2>/dev/null; do sleep 60; done
while true; do
 if python3 "$e/code/live_status.py" > "$e/STATUS.md.r02.tmp"; then mv "$e/STATUS.md.r02.tmp" "$e/STATUS.md"; fi
 if ! tmux has-session -t '=task390-next-after-rejection' 2>/dev/null && ! tmux has-session -t '=task390-round02-supervisor' 2>/dev/null; then break; fi
 sleep 60
done
