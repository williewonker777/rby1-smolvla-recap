#!/usr/bin/env bash
# CFG chain of a RECAP round (TASK-390, Claude). Usage: continue.bash ROUND BETA   (ROUND 04q, 04r or 06)
# Waits until the round's chain has ended, requires its candidate to be ready, then:
# build ../round-<ROUND>-cfg<BETA>/ (make_cfg_arm.py: same weights, recap_cfg guidance step) -> CPU CFG smoke ->
# development screen (9390-9393, reused R1/B0; candidate > R1 and >= B0) -> confirmation (9560-9579,
# superiority over B0) only after a development pass. One GPU stage at a time through runstage.bash.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
round="${1:?round, 04q, 04r or 06}"; beta="${2:?beta, e.g. 2}"; tag="${beta//./p}"
case "$round" in
  04q) src=round-04q-smooth;;
  04r) src=round-04r-mc;;
  06) src=round-06-repeat;;
  *) exit 2;;
esac
q="$e/$src"; v="$e/round-$round-cfg$tag"
log="$c/supervisor-$round-beta-$tag.log"
step() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$log"; }
exec 9>"$c/supervisor-$round-beta-$tag.lock"; flock -n 9
trap 'rc=$?; if ((rc)); then step "STOPPED rc=$rc line=$LINENO"; fi' EXIT
step "WAIT_ROUND${round^^}_CHAIN"
while pgrep -f "continue-round$round[.]bash|$src/(run|eval)[.]bash|$src/actor_from_base[.]py" >/dev/null; do
  sleep 30
done
if tail -n 1 "$e/round$round-supervisor.log" | grep -qE ' (CHAIN_)?STOPPED '; then step "ROUND${round^^}_CHAIN_FAILED"; exit 4; fi
jq -e '.passed==true' "$q/actor-ready/cpu-smoke.json" >/dev/null
source "$w/lab-env.bash"; cd "$p"
export PYTHONPATH="$e/code:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ ! -d "$v" ]]; then
  step BUILD_CFG_ARM "$round" "$beta"
  CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$c/make_cfg_arm.py" "$round" "$beta"
fi
CUDA_VISIBLE_DEVICES="" ./run_python.sh -B "$c/make_cfg_arm.py" "$round" "$beta" --check
if [[ ! -s "$v/cfg-smoke.json" ]]; then
  step CFG_SMOKE
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ./run_python.sh -B "$c/smoke_cfg.py" \
    --cfg "$v/deploy/pretrained_model" --reference "$q/actor-ready/deploy/pretrained_model" \
    --episode "$e/round-04-acquisition/autonomous/train/T1/seed-4041" --work "$v/smoke-work" \
    --output "$v/cfg-smoke.json" --frame 0
fi
step DEVELOPMENT_SCREEN
rc=0; bash "$v/eval.bash" development || rc=$?
if ((rc == 10)); then step DEVELOPMENT_NOT_PASSED "$(jq -c '{totals,per_task}' "$v/development-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step DEVELOPMENT_PASSED "$(jq -c '{totals,per_task}' "$v/development-report.json")"
step CONFIRMATION
rc=0; bash "$v/eval.bash" confirmation || rc=$?
if ((rc == 10)); then step CONFIRMATION_NOT_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$v/confirmation-report.json")"; exit 0; fi
((rc == 0)) || exit "$rc"
step CONFIRMATION_PASSED "$(jq -c '{totals,vs_R1_pp,vs_B0_pp}' "$v/confirmation-report.json")"
