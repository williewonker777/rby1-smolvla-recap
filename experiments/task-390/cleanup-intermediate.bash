#!/usr/bin/env bash
# TASK-390 (Claude, 2026-12-02 00:25): delete the intermediate training checkpoints of the Round11/Round12 specialist runs as
# soon as each run has finished (actor_run.json is written after its deploy copy), under the user's 2026-12-01 rule
# ("필요없는 부분 파일 정리하고 지우면서 해"): keep the checkpoints/last target, deploy/ and actor-ready/; list every deletion
# under local/evidence/disk-cleanup-20261202/. Without this the 18 GB reserve of runstage.bash would block the evaluations
# (31.6 GB free at 00:24; Round11 training writes about 12 GB). Exits once every listed run is handled, or after 36 hours.
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
list="$(realpath -m "$e/../disk-cleanup-20261202")/task390-intermediate-checkpoints.txt"
mkdir -p "$(dirname "$list")"
runs=(round-11-iter/actor-raw-T10 round-11-iter/actor-raw-T7 round-12-iter/actor-raw-T3 round-12-iter/actor-raw-T9)
declare -A handled=()
end=$(( $(date +%s) + 36 * 3600 ))
while (( ${#handled[@]} < ${#runs[@]} && $(date +%s) < end )); do
  for r in "${runs[@]}"; do
    [[ -n "${handled[$r]:-}" ]] && continue
    d="$e/$r"
    [[ -s "$d/actor_run.json" ]] || continue
    last="$(readlink -e "$d/checkpoints/last")"
    for c in "$d"/checkpoints/[0-9][0-9][0-9][0-9][0-9][0-9]; do
      [[ -d "$c" && ! -L "$c" && "$(readlink -e "$c")" != "$last" ]] || continue
      sz="$(du -sb "$c" | cut -f1)"
      rm -rf -- "${c:?}"
      printf '%s deleted %s bytes=%s (kept last=%s)\n' "$(date -Is)" "$c" "$sz" "$last" | tee -a "$list"
    done
    handled[$r]=1
    printf '%s handled %s free=%s\n' "$(date -Is)" "$r" "$(df -B1 --output=avail "$e" | tail -1)" | tee -a "$list"
  done
  sleep 120
done
