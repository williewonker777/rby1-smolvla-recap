#!/usr/bin/env bash
# Round11-iter chain (TASK-390, Claude, delegated): round-11-iter/acquire.bash (waits for the Round10 chain) -> run.bash.
# The evaluation files are written after the Round10 result (the candidate composition depends on it).
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-11-iter"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round11-supervisor.log"; }
exec 9>"$e/round11-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
step ACQUISITION
bash "$t/acquire.bash"
step TRAINING
bash "$t/run.bash"
step ROUND11_TRAINED
