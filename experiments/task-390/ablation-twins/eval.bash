#!/usr/bin/env bash
# TASK-390 ablation scoring: each twin on the public seeds 100000-100049 with the same stock command as the RECAP candidate's
# public groups (public-candidate/run.bash: --episodes 50 --n-action-steps 50 --no-video --device cuda:0), through
# runstage.bash (simulator lock, meter, disk reserve); then report.py.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$c/supervisor.log"; }
cd "$p"
for t in T3 T7 T10 T9; do
  jq -e '.passed==true' "$c/actor-ready-$t/cpu-smoke.json" >/dev/null
  label="twin-public-$t"
  if [[ -s "$c/public/$t/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$t" --episodes 50 \
    --policy-path "$c/actor-ready-$t/deploy/pretrained_model" --output "$c/public" --n-action-steps 50 --no-video --device cuda:0
  step TWIN_PUBLIC "$t" "$(jq -c '{successes,episodes}' "$c/public/$t/summary.json")"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$c/report.py" | tee "$c/report.log"
step TWINS_DONE "$(jq -c '{per_task,pooled}' "$c/ablation-report.json")"
