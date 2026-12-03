#!/usr/bin/env bash
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; p="$w/lightwheel_rby1_transfer"; base="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"; r1="$w/runs/recap-pair/R1/deploy/pretrained_model"; hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
cd "$p"; source "$w/lab-env.bash"; export PYTHONPATH="$p/vla_lab/scripts:$p/scripts" PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1
(cd "$e"; sha256sum -c --quiet registration.sha256); (cd "$e/code"; sha256sum -c --quiet acquisition-code.sha256)
sha256sum -c --quiet "$w/score-recovery-20261126/checkout/evaluation-fixtures.sha256"
sha256sum -c --quiet "$w/score-recovery-20261126/checkout/scene-fixtures.sha256"
(cd "$r1"; sha256sum -c --quiet "$w/delivery-final/R1-DEPLOY.sha256")
exec 9>"$e/acquisition.lock"; flock -n 9 || exit 2
exec 8>"$w/human-correction-study/locks/simulator.lock"
run() {
 local label="$1"; shift
 [[ "$(df --output=avail -B1 "$e" | tail -1)" -gt 18000000000 ]]
 if [[ ! -f "$e/logs/$label-usage.json" ]]; then
   [[ ! -e "$e/logs/$label.log" ]] || { echo "partial log: $label"; return 3; }
   flock -x 8
   echo "BEGIN $label $(date -Is)"
   ./run_python.sh vla_lab/scripts/meter_human_study.py --prefix "$e/logs/$label" -- "$@" > "$e/logs/$label.log" 2>&1 || { echo "FAILED $label"; return 1; }
   flock -u 8
 fi
 jq -e '.exit_code==0 and .samples>0 and .error==null and .device_peak_mib<=15000' "$e/logs/$label-usage.json">/dev/null
}
for seed in 4020 4022; do
 d="$w/human-correction-study/control/train/T3/seed-$seed"
 run "old-repair-T3-$seed" ./run_python.sh "$e/code/repair_round01_grasp.py" --parent "$d" --output "$e/repairs/grasp"
 ch="$e/repairs/grasp/train/T3/seed-$seed/manifest.json"; test -s "$ch"; jq -c '{task,seed,prefix_actions,success_original,executed_actions,train_eligible}' "$ch"
done
(
 source "$w/train-env.bash"; export PYTHONPATH="$p/vla_lab/scripts:$p/scripts" PYTHONDONTWRITEBYTECODE=1 HF_DATASETS_OFFLINE=1
 run anchor ./run_python.sh "$e/code/fit_fixed_anchor.py" --base "$base" --replay "$hist" --output "$e/anchor" --steps 750 --warmup 75 --lr 8e-6
 jq -e '.kind=="iter-recap-positive-demo-anchor" and .steps==750 and .optimizer_consumed_counts.oracle==12000 and .model_sha256!=.initial_model_sha256' "$e/anchor/actor_run.json">/dev/null
 echo "ANCHOR_VERIFY_PASS $(date -Is)"
)
for t in T1 T2 T3 T8 T4 T5 T6 T7 T9 T10; do
 run "parents-$t" ./vla_lab/collect_recap_rollouts.sh --task "$t" --seeds 4025 4026 4027 4028 4029 --split train --output "$e/autonomous" --policy-path "$r1" --device cuda:0
 for s in 4025 4026 4027 4028 4029; do
   d="$e/autonomous/train/$t/seed-$s"; test -s "$d/execution.npz"; test -s "$d/terminal_observation.npz"
   jq -e --arg t "$t" --argjson s "$s" '.task==$t and .seed==$s and .split=="train" and .train_eligible and .action_source=="autonomous_policy" and .policy.sha256=="c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061" and .success_label_source=="success_original" and (.success_original|type)=="boolean" and .fps==15 and .n_action_steps==50 and .executed_actions==.terminal_observation_index' "$d/manifest.json" >/dev/null
 done
 echo "NEW_PARENTS_VERIFIED $t $(date -Is)"
done
echo "ACQUISITION_COMPLETE $(date -Is)"
