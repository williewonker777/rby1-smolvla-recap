#!/usr/bin/env bash
# Round06 phases B-D (TASK-390, Claude). After acquire.bash: corpus (CPU) -> Round06 copies -> SmolVLA image
# embeddings of the new episodes (GPU; C978 files reused) -> critic (CPU) -> choice of the advantage horizon
# on the new B0 rollouts (CPU, rule below) -> labels (CPU) -> 60,000-step RECAP actor from smolvla_base (GPU)
# -> canonical deploy -> CPU reload smoke -> CPU probes (diagnostic only; no early stop in this round).
# Horizon rule (fixed 2026-11-29 before any Round06 label existed): among N = 50 (paper) and N = Monte Carlo,
# use the one whose labels carry more action information on the Round06 B0 rollout frames
# (code/label_action_effect.py --only-round round06, matching.cross_minus_same_arm_distance_adjusted);
# a tie keeps 50. Never evaluates a policy. Re-entrant: finished steps are skipped; a failed step stops.
set -euo pipefail
c="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; e="$(dirname "$c")"
w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"
b0="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
init="$e/round-04p-paper/init"
witness="$e/round-04-acquisition/autonomous/train/T1/seed-4041"
source "$w/lab-env.bash"; cd "$p"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONPATH="$c:$e/code:$e/round-04p-paper:$p/vla_lab/scripts:$p/scripts"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py() { ./run_python.sh -B "$@"; }
step() { printf '%s %s\n' "$(date -Is)" "$*"; }
exec 9>"$c/training.lock"; flock -n 9
jq -e '.tensors_equal_to_base==500' "$init/init-check.json" >/dev/null
if [[ ! -s "$c/corpus.json" ]]; then
  step BUILD_CORPUS
  py "$c/build_corpus.py" 2>&1 | tee "$c/build-corpus.log"
fi
jq -e '.production_complete==true' "$c/corpus.json" >/dev/null
cs="$(sha256sum "$c/corpus.json" | cut -d' ' -f1)"
step CORPUS "$cs" "$(jq -c .summary "$c/corpus.json")"
if [[ ! -s "$c/copies.json" ]]; then
  step MAKE_COPIES
  (cd "$c" && python3 -B make_copies.py "$cs")
fi
(cd "$c" && python3 -B make_copies.py "$cs" --check >/dev/null)
if [[ ! -e "$c/vla-features.done" ]]; then
  step LINK_FEATURES
  py "$c/link_features.py"
  step VLA_FEATURES
  "$e/runstage.bash" round06-vla-features train ./run_python.sh -B "$c/vla_features.py" --device cuda --batch 64
  [[ "$(find "$c/vla-features" -maxdepth 1 -regextype posix-extended -regex '.*/[0-9a-f]{32}\.npz' | wc -l)" == "$(jq '.episodes|length' "$c/corpus.json")" ]]
  touch "$c/vla-features.done"
fi
if [[ ! -s "$c/value/value-report.json" ]]; then
  step VALUE_FIT
  py "$c/value_fit.py" fit 2>&1 | tee "$c/value-fit.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$c/value/value-report.json" >/dev/null; then
  step VALUE_GATE_FAILED "$(jq -c .checks "$c/value/value-report.json")"; exit 10
fi
if [[ ! -s "$c/n-choice.json" ]]; then
  step N_CHOICE
  d="$c/label-variants"
  [[ -d "$d" ]] || py "$e/code/label_variants.py" "$d" n50_w25 mc_w25
  for v in n50_w25 mc_w25; do
    [[ -s "$d/effect-$v.json" ]] || py "$e/code/label_action_effect.py" --corpus "$c/corpus.json" --labels "$d/$v.npz" \
      --features "$c/vla-features" --b0 "$b0" --only-round round06 --output "$d/effect-$v.json" | grep LABEL_ACTION_EFFECT
  done
  python3 -B - "$d" "$c/n-choice.json" <<'EOF'
import json, sys
from pathlib import Path
d, out = Path(sys.argv[1]), Path(sys.argv[2])
v = {k: json.loads((d / f"effect-{k}.json").read_text())["matching"]["cross_minus_same_arm_distance_adjusted"] for k in ("n50_w25", "mc_w25")}
n = 100_000 if v["mc_w25"] > v["n50_w25"] else 50
out.write_text(json.dumps(dict(rule="larger state-corrected matching effect on round06 B0 rollout frames; tie keeps 50",
                               effects=v, n_step=n), indent=2) + "\n")
print("N_CHOICE", n, json.dumps(v))
EOF
fi
n_step="$(jq -r .n_step "$c/n-choice.json")"
if [[ ! -s "$c/labels/value-report.json" ]]; then
  step LABELS "n_step=$n_step"
  py "$c/test_smooth_labels.py"
  py "$c/smooth_labels.py" --n-step "$n_step" 2>&1 | tee "$c/labels.log"
fi
if ! jq -e '.viable==true and (.labels_sha256|length)==64' "$c/labels/value-report.json" >/dev/null; then
  step LABEL_GATE_FAILED "$(jq -c .checks "$c/labels/value-report.json")"; exit 10
fi
step LABELS_READY "$(jq -c '{n:.n_step,sep:.autonomous_outcome.separation,run:.autonomous_median_run_frames,shares:.positive_set_shares,sha:.labels_sha256}' "$c/labels/value-report.json")"
if [[ ! -s "$c/actor-raw/actor_run.json" ]]; then
  step TRAIN_ACTOR_60000
  "$e/runstage.bash" round06-actor train ./run_python.sh -B "$c/actor_from_base.py" train --output "$c/actor-raw"
fi
if [[ ! -d "$c/actor-ready" ]]; then
  step CANONICAL_DEPLOY
  py "$e/code/canonical_deploy.py" --raw "$c/actor-raw" --base "$init/pretrained_model" --output "$c/actor-ready"
fi
if [[ ! -s "$c/actor-ready/cpu-smoke.json" ]]; then
  step CPU_RELOAD_SMOKE
  py "$e/code/smoke_deploy.py" --raw "$c/actor-raw/deploy/pretrained_model" \
    --ready "$c/actor-ready/deploy/pretrained_model" --base "$b0" --episode "$witness" --frame 0 \
    --output "$c/actor-ready/cpu-smoke.json"
fi
jq -e '.passed==true' "$c/actor-ready/cpu-smoke.json" >/dev/null
probe="$e/diagnostics/indicator-probe-round06.json"
if [[ ! -s "$probe" ]]; then
  step INDICATOR_PROBE
  if py "$e/code/probe_indicator.py" --policy "$c/actor-ready/deploy/pretrained_model" --b0 "$b0" \
       --corpus "$c/corpus.json" --labels "$c/labels/value-labels.npz" --per-group 12 \
       --output "$probe" >"$e/logs/indicator-probe-round06.log" 2>&1; then
    step INDICATOR_PROBE_DONE "$(jq -c '.summary|map_values({pos_neg:.pos_neg.arm,noise:.noise_spread.arm,closer:.matching_condition_closer_share_arm})' "$probe")"
  else
    step INDICATOR_PROBE_FAILED_NOT_GATING
  fi
fi
step ROUND06_CANDIDATE_READY "$c/actor-ready/deploy/pretrained_model"
