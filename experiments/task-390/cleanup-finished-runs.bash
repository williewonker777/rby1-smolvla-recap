#!/usr/bin/env bash
# TASK-390 (Claude, 2026-12-02 10:08; user: "필요없는 부분 파일 정리하고 지우면서 해"): for each listed specialist run, once its
# canonical deploy passed the CPU reload smoke (actor-ready-<task>/cpu-smoke.json), delete the run's checkpoints/ folder when
# deploy/ holds byte-identical weights (cleanup-checkpoints-dedupe.py --only RUN). Keeps deploy/, actor-ready/, actor_run.json.
# Replaces cleanup-intermediate.bash. Exits once every run is handled, or after 72 hours.
# 2026-12-02 19:00: run list changed (Round12 T3/T9 handled; Round13 stood down) to the twin runs and Round13b-T4.
# 2026-12-02 20:05: Round13 revived after Round13b-T4 (fresh-seed protocol); its T7/T10 runs added.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs=(ablation-twins:T10 ablation-twins:T7 ablation-twins:T3 ablation-twins:T9 round-13b-t4:T4 round-13-iter:T7 round-13-iter:T10)
declare -A handled=()
end=$(( $(date +%s) + 72 * 3600 ))
while (( ${#handled[@]} < ${#runs[@]} && $(date +%s) < end )); do
  for r in "${runs[@]}"; do
    [[ -n "${handled[$r]:-}" ]] && continue
    d="$e/${r%%:*}"; t="${r##*:}"
    jq -e '.passed==true' "$d/actor-ready-$t/cpu-smoke.json" >/dev/null 2>&1 || continue
    [[ -s "$d/actor-raw-$t/actor_run.json" && -d "$d/actor-raw-$t/checkpoints" ]] && python3 -B "$e/cleanup-checkpoints-dedupe.py" --only "$d/actor-raw-$t"
    handled[$r]=1
    printf '%s handled %s free=%s\n' "$(date -Is)" "$r" "$(df -B1 --output=avail "$e" | tail -1)" | tee -a "$e/../disk-cleanup-20261202/task390-intermediate-checkpoints.txt"
  done
  sleep 120
done
