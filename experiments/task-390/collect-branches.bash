#!/usr/bin/env bash
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; exec 9>"$e/repairs.lock"; flock -n 9 || exit 3
(cd "$e/code"; sha256sum -c --quiet acquisition-code.sha256; sha256sum -c --quiet phase2-source.sha256; sha256sum -c --quiet partial-source.sha256)
mkdir -p "$e/repairs/status"
for t in T1 T2 T3 T8 T4 T5 T6 T7 T9 T10; do
 case "$t" in T1|T2|T3|T8) method=grasp;; T4|T5|T6|T10) method=fixture;; T7|T9) method=partial;; esac
 until grep -q "^NEW_PARENTS_VERIFIED $t " "$e/logs/parents-runner.log"; do
    if ! tmux has-session -t '=task390-recap-parents' 2>/dev/null; then echo "PARENT_QUEUE_INCOMPLETE $t"; exit 4; fi
    sleep 10
 done
 for s in 4025 4026 4027 4028 4029; do
   par="$e/autonomous/train/$t/seed-$s"; out="$e/repairs/$method/train/$t/seed-$s"; label="repair-$method-$t-$s"; result="$e/repairs/status/$t-$s.txt"
   if jq -e '.success_original==true' "$par/manifest.json" >/dev/null; then
      echo autonomous_success_no_intervention >"$result"; continue
   fi
   jq -e '.success_original==false and .termination=="horizon" and .split=="train"' "$par/manifest.json" >/dev/null
   if "$e/runstage.bash" "$label" sim ./run_python.sh "$e/code/repair_round01_$method.py" --parent "$par" --output "$e/repairs/$method" && test -s "$out/manifest.json"; then
      jq -cer '{task,seed,prefix_actions,executed_actions,success_original,correction_verified,termination}' "$out/manifest.json" | tee "$result"
   else
      echo "invalid_replay_check_log $label" | tee "$result"
      # Keep this failed attempt distinct; do not reclassify its parent. Fail the final collection gate.
   fi
 done
done
if grep -ql invalid_replay_check_log "$e"/repairs/status/*.txt; then echo INVALID_ATTEMPT_REQUIRES_REVIEW; exit 5; fi
[[ "$(find "$e/repairs/status" -name '*.txt' | wc -l)" == 50 ]]
echo "ALL_PARENTS_REPAIR_DECISIONS_COMPLETE $(date -Is)"
