#!/usr/bin/env bash
# Round12-iter chain (TASK-390, Claude, delegated): round-12-iter/acquire.bash (waits for the Round11 evaluation chain to end
# without a pass) -> run.bash. The evaluation files (round-12-iter/make_eval.py) were fixed before any Round11 result.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; t="$e/round-12-iter"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/round12-supervisor.log"; }
exec 9>"$e/round12-chain.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO"; fi' EXIT
step ACQUISITION
bash "$t/acquire.bash"
step TRAINING
bash "$t/run.bash"
step ROUND12_TRAINED
