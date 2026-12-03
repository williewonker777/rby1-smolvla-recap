#!/usr/bin/env bash
# Round13-iter copy of round-12-iter/eval.bash (round-13-iter/make_eval.py): only the Round13 T7/T10 specialists run;
# the T3/T9 groups are their source iteration's own (arms.source_t3_t9). Round12-iter text:
# Round12-iter copy of round-11-iter/eval.bash (round-12-iter/make_eval.py): only the Round12 T3/T9 specialists run;
# the T7/T10 groups are their source iteration's own (arms.source_t7_t10). Round11-iter text:
# Round11-iter copy of round-06-spec/eval.bash (round-11-iter/make_eval.py): only the Round11 T7/T10 specialists run;
# the T3 groups are Round09-vlm's own. Round06-spec text:
# Round06-spec unassisted evaluation with the stock evaluator (15 Hz, 50/50 chunk/replan, original success and
# horizons). Only the T3/T7/T10 specialists run (the candidate is B0 itself on the other seven tasks, whose reused
# B0 groups stand for it; arms.py). R1/B0 are reused; every reused group is checked before the GPU is used.
# Usage: eval.bash development | eval.bash confirmation   (confirmation only after a development pass)
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
phase="${1:?development or confirmation}"
case "$phase" in
  development) n=4; seeds="$e/round-04b-plain/development-seeds";;
  confirmation) n=20; seeds="$e/round-04c-controls/confirmation-seeds";;
  *) exit 2;;
esac
while IFS= read -r smoke; do jq -e '.passed==true' "$smoke" >/dev/null; done < <(cd "$v" && python3 -B -c '
import arms
for t in arms.TARGET:
    if t not in arms.FRESH:
        print(arms.spec(t).parent.parent / "cpu-smoke.json")')
for task in T7 T10; do jq -e '.passed==true' "$v/actor-ready-$task/cpu-smoke.json" >/dev/null; done
if [[ "$phase" == confirmation ]]; then
  jq -e '.criterion_passed==true' "$v/development-report.json" >/dev/null || { echo "development did not pass"; exit 3; }
fi
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$phase" --check-reused
exec 9>"$v/evaluation.lock"; flock -n 9
cd "$p"
for task in T7 T10; do
  label="eval-round13-$phase-candidate-$task"
  if [[ -s "$v/$phase/candidate/$task/episodes.json" && -s "$e/logs/$label-usage.json" ]]; then continue; fi
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" \
    --seeds-dir "$seeds" --episodes "$n" --policy-path "$v/actor-ready-$task/deploy/pretrained_model" --output "$v/$phase/candidate" \
    --horizons "$e/fixtures/eval_horizons.json" --n-action-steps 50 --no-video --device cuda:0
  test -s "$v/$phase/candidate/$task/episodes.json"
  jq -c '{arm:"candidate",task:.task,successes:.successes,episodes:.episodes}' "$v/$phase/candidate/$task/summary.json"
done
PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$phase"
