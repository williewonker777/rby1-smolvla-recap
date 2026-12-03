#!/usr/bin/env bash
# TASK-390 public score of a confirmed candidate (Claude, delegated; fixed 2026-12-02 before any RECAP public run).
# Runs the stock evaluator on the public seeds for the round's TARGET specialists only (B0's own public episodes stand
# for the other tasks; report.py), through runstage.bash (simulator lock, meter, disk reserve). Usage: run.bash ROUND_DIR
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
round="${1:?round dir}"; rd="$e/$round"
jq -e '.criterion_passed==true' "$rd/confirmation-report.json" >/dev/null || { echo "confirmation did not pass"; exit 3; }
mkdir -p "$v/$round"
exec 9>"$v/$round/public.lock"; flock -n 9
mapfile -t jobs < <(cd "$rd" && python3 -B -c '
import arms
for t in arms.TARGET:
    print(t, arms.policy("candidate", t))')
cd "$p"
for job in "${jobs[@]}"; do
  task="${job%% *}"; policy="${job#* }"
  ./run_python.sh - "$policy/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
assert c["type"] == "smolvla" and c["n_action_steps"] == 50 and c["chunk_size"] == 50, c
PY
  label="public-${round}-candidate-$task"
  if [[ -s "$v/$round/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" --episodes 50 \
    --policy-path "$policy" --output "$v/$round" --n-action-steps 50 --no-video --device cuda:0
  jq -c '{task:.task,successes:.successes,episodes:.episodes}' "$v/$round/$task/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$round"
