#!/usr/bin/env bash
# Round13b-T4 fresh confirmation (TASK-390, Claude, delegated, 2026-12-02; fixed before any Round13b rollout).
# Why fresh seeds: the confirmation seeds 9560-9579 were reused by every round since Round04c, and the Round12 candidate
# that passed on them lost T3 and T9 on the public seeds. Here B0 and the Round13b T4 specialist both run fresh on the T4
# seeds 9580-9619 (40 each; fresh-seeds/T4.json), with the stock evaluator, stock horizons, n_action_steps 50 and
# --no-video, through runstage.bash. report.py then applies the inclusion rule (specialist successes > B0 successes on the
# same seeds) and writes confirmation-report.json, which public-candidate/run.bash requires.
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
jq -e '.passed==true' "$v/actor-ready-T4/cpu-smoke.json" >/dev/null
exec 9>"$v/evaluation.lock"; flock -n 9
mapfile -t jobs < <(cd "$v" && python3 -B -c '
import arms
for arm in ("candidate", "B0"):
    print(arm, arms.policy(arm, "T4"))')
cd "$p"
for job in "${jobs[@]}"; do
  arm="${job%% *}"; policy="${job#* }"
  label="eval-round13bt4-fresh-$arm-T4"
  if [[ -s "$v/fresh/$arm/T4/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task T4 --seeds-dir "$v/fresh-seeds" \
    --episodes 40 --policy-path "$policy" --output "$v/fresh/$arm" --n-action-steps 50 --no-video --device cuda:0
  test -s "$v/fresh/$arm/T4/episodes.json"
  jq -c --arg arm "$arm" '{arm:$arm,task:.task,successes:.successes,episodes:.episodes}' "$v/fresh/$arm/T4/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py"
