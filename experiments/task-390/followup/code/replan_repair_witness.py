"""Audit stock 50-action decision timing on actual TRAIN repair/witness records."""
import argparse
import json
from pathlib import Path

import numpy as np

import t9_empty_pick as t9

E = t9.E
S = E/"followup"
N = E/"next-round"
OUT = S/"actor-correction-probe/replan-repair-witness.json"
W = (E/"../../workspaces/task-387-rby1-smolvla-recap").resolve()
CHUNK = 50


def grid(t):
    if type(t) is not int or t < 0:
        raise ValueError("nonnegative pre-action frame required")
    return (t + CHUNK - 1)//CHUNK*CHUNK


def policy_clock():
    r3 = E/"round-01/specialist-ready/deploy/pretrained_model/config.json"
    r1 = W/"runs/recap-pair/R1/deploy/pretrained_model/config.json"
    runtime = W/"lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py"
    evaluator = W/"lightwheel_rby1_transfer/vla_lab/scripts/eval_smolvla.py"
    for path in (r3, r1):
        c = t9.load(path)
        t9.need(c["n_action_steps"] == c["chunk_size"] == CHUNK, "policy does not use the declared stock queue")
    impl, runner = runtime.read_text(), evaluator.read_text()
    t9.need("return len(self._queues[ACTION]) == 0" in impl
            and "[: self.config.n_action_steps]" in impl and "policy.reset()" in runner
            and "policy.select_action(pre(batch))" in runner, "stock control logic changed")
    return {str(p): t9.sha(p) for p in (r3, r1, runtime, evaluator)}


def t4_original_witness():
    path = S/"train-diagnostics/latest-r3-drawer-4030.json"
    w = t9.load(path)
    pilot_path = N/"pilot-repair-4030-audit.json"
    pilot = t9.load(pilot_path)
    parent = Path(w["source"])
    p = t9.load(parent/"manifest.json")
    frames = w["frames"]
    t9.need(p["split"] == "train" and p["task"] == "T4" and p["seed"] == 4030
            and p["success_original"] is False and p["executed_actions"] == p["horizon"] == len(frames) == 516
            and p["n_action_steps"] == CHUNK and str(parent) == pilot["parent"]
            and pilot["original_success"] is True and pilot["cut"] == 180
            and w["diagnostic_only"] is True and w["train_eligible"] is False and w["new_training_labels"] is False
            and w["explicit_scene_reset_count"] == 1
            and all(t9.sha(parent/key) == s for key, s in w["source_hashes"].items()), "invalid R3 TRAIN physical witness")
    with np.load(parent/"execution.npz", allow_pickle=False) as src:
        t9.need(np.array_equal(np.asarray([f["applied_target"] for f in frames]), src["simulator_targets"])
                and all(f["action_index"] == f["before"]["source_state_index"] == i and
                        f["before"]["alignment"] == {"pass": True, "state_max_abs": 0.0}
                        for i, f in enumerate(frames)), "witness does not contain exact original replays")
    def take(t):
        ctx = frames[t]["before"]
        return {k: ctx[k] for k in ("drawer_travel", "handle", "tcp", "tcp_handle_distance", "grip_open")}

    start, later = pilot["cut"], grid(pilot["cut"])
    a, b = take(start), take(later)
    return {"task": "T4", "seed": 4030, "policy": "R3", "earliest_physical_success_proven_at": start,
            "next_stock_replan_at": later, "continued_original_parent": True, "exact_replay_frames": len(frames),
            "at_physical_repair_start": a, "at_next_original_replan": b,
            "treatment_unproven_on_grid": True, "remaining_actions": len(frames)-later,
            "witness_sha256": t9.sha(path), "successful_off_grid_physics_sha256": t9.sha(pilot_path)}


def t9_original_witness(index):
    h, c, _, r = t9.inspect_trace(4028, index)
    earliest, proof = t9.first_trigger(h, c, t9.failure_evidence)
    t9.need(earliest == 94 and r["cut"] is None and len(h) == t9.HORIZON, "different original empty-pick replay")
    now = grid(earliest)
    aligned = t9.failure_evidence(h[:now+1], c[:now+1], "T9")
    t9.need(aligned and aligned["remaining_actions"] == t9.HORIZON-now and aligned["action_index"] == now,
            "no independently measurable failure at the next allowed decision")
    return {"task": "T9", "seed": 4028, "policy": "R1", "earliest_measured_trigger": earliest,
            "next_stock_replan_at": now, "known_detected_at_all_frames_since_first": all(
                t9.failure_evidence(h[:i+1], c[:i+1], "T9") for i in range(earliest, now+1)),
            "tcp_at_next_replan": h[now, 1:4].tolist(), "next_replan_guard": aligned,
            "remaining_actions": t9.HORIZON-now, "no_physics_treatment_result_at_either_start": True,
            "exact_source_sha256": r["all_files_sha256"]["execution.npz"]}


def analyze():
    src = E/"branch-index.json"
    index = t9.load(src)
    t9.need(index["complete"] is True and len(index["accepted"]) == 26, "wrong Round01 audited repair set")
    rows = []
    for r in index["records"]:
        if not r["success_original"]:
            continue
        doc = t9.load(Path(r["parent"])/"manifest.json")
        t9.need(r["path"] in index["accepted"] and r["prefix_unchanged"] and r["cut"] > 0
                and doc["split"] == "train" and doc["success_original"] is False and doc["train_eligible"] is True
                and doc["n_action_steps"] == CHUNK, "repair not an actual original failed TRAIN decision")
        cut = r["cut"]
        rows.append(dict(task=r["task"], seed=r["seed"], actual_teacher_start=cut, next_policy_query=grid(cut),
                         waiting_actions=grid(cut)-cut, actual_teacher_actions=r["teacher_actions"],
                         after_offgrid_wait_success_unproven=grid(cut) > cut))
    arr = np.asarray([r["waiting_actions"] for r in rows], int)
    return {"kind": "actual-train-50-action-recovery-timing-witness-v1", "baseline_index_sha256": t9.sha(src),
            "policy_clock_sha256": policy_clock(), "round01_successful_repairs": len(arr),
            "off_grid_repairs": int(np.count_nonzero(arr)), "min_median_max_wait_actions": [int(arr.min()), float(np.median(arr)), int(arr.max())],
            "new_physically_repaired_rows": 0, "eval_data_used": False, "all_train_only": True, "rows": rows,
            "two_exact_parent_witnesses": [t4_original_witness(), t9_original_witness(index)],
            "inference_limit": "A prior teacher fork does not prove treatment success after waiting. "
                               "Rerun a separate registered TRAIN branch when the GPU is available, leave official 50/50 unchanged."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    result = json.dumps(analyze(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if ap.parse_args().write:
        with OUT.open("x") as sink:
            sink.write(result)
    else:
        print(result, end="")
