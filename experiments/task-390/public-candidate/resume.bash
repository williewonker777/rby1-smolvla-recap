#!/usr/bin/env bash
# TASK-390 public score, resume after a crashed stage (Claude, 2026-12-02 17:10). The stock evaluator process of
# public-round-12-iter-candidate-T9 died at episode 16/50 with a native segfault inside Python's garbage collector
# (kernel: python[1002567] segfault, 17:06:45; no GPU fault). runstage.bash refuses to rerun an unsealed label, so a crashed
# task is moved whole to <round>.interrupted/<task>-a<k>-<time>/ and rerun from seed 100000 under the next attempt label
# (-a2, -a3). Finished tasks (episodes.json plus a sealed usage file) are kept. Then report.py, as in run.bash.
# Usage: resume.bash ROUND_DIR
set -euo pipefail
v="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$v")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
round="${1:?round dir}"; rd="$e/$round"; out="$v/$round"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$e/public-supervisor.log"; }
jq -e '.criterion_passed==true' "$rd/confirmation-report.json" >/dev/null
exec 9>"$out/public.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "CHAIN_STOPPED rc=$rc line=$LINENO (resume)"; fi' EXIT
step PUBLIC_RESUMED "$round"
mapfile -t jobs < <(cd "$rd" && python3 -B -c '
import arms
for t in arms.TARGET:
    print(t, arms.policy("candidate", t))')
cd "$p"
sealed() { local t="$1" l; for l in "$e"/logs/public-"$round"-candidate-"$t"{,-a2,-a3,-a4}-usage.json; do
  [[ -s "$l" ]] && jq -e '.exit_code==0 and .error==null' "$l" >/dev/null && return 0; done; return 1; }
for job in "${jobs[@]}"; do
  task="${job%% *}"; policy="${job#* }"
  if [[ -s "$out/$task/episodes.json" ]] && sealed "$task"; then continue; fi
  label="public-${round}-candidate-$task"; k=1
  while [[ -e "$e/logs/$label-command.txt" || -e "$e/logs/$label.log" ]]; do k=$((k + 1)); label="public-${round}-candidate-$task-a$k"; done
  if [[ -e "$out/$task" ]]; then
    dest="$v/$round.interrupted/$task-a$((k - 1))-$(date +%Y%m%dT%H%M%S)"; mkdir -p "$(dirname "$dest")"; mv "$out/$task" "$dest"
    step PUBLIC_MOVED_INTERRUPTED "$task" "$dest"
  fi
  step PUBLIC_TASK_START "$task" "$label"
  "$e/runstage.bash" "$label" sim ./run_python.sh vla_lab/scripts/eval_smolvla.py --task "$task" --episodes 50 \
    --policy-path "$policy" --output "$out" --n-action-steps 50 --no-video --device cuda:0
  step PUBLIC_TASK_DONE "$task" "$(jq -c '{successes,episodes}' "$out/$task/summary.json")"
done
rc=0; PYTHONDONTWRITEBYTECODE=1 python3 -B "$v/report.py" "$round" || rc=$?
if ((rc == 10)); then step PUBLIC_NOT_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$out/public-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step PUBLIC_PASSED "$(jq -c '{totals,vs_B0_pp,per_task}' "$out/public-report.json")"
