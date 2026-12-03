"""Recompute recorded CPU action errors from the actual outputs and TRAIN targets."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

import diagnose_actor_corrections as d


def verify_metric(row, action, parent, teacher):
    a, p, t = [np.asarray(x, dtype=np.float64) for x in (action, parent, teacher)]
    err = lambda u, v: (np.mean((u[:, :14]-v[:, :14]) ** 2)) ** .5
    bits = lambda x: x[:, 14:] > .5
    delta = (t-p)[:, :14]
    denom = np.sum(delta ** 2)
    pred = {
        "arm_RMSE_to_success_rad": err(a, t), "arm_RMSE_to_failed_parent_rad": err(a, p),
        "arm_parent_vs_teacher_RMSE_rad": err(p, t),
        "teacher_direction_projection": np.sum((a-p)[:, :14]*delta)/denom if denom > 1e-8 else None,
        "repair_grip_mismatch_count": np.sum(bits(a) != bits(t)),
        "failed_parent_grip_mismatch_count": np.sum(bits(a) != bits(p)),
        "teacher_vs_parent_grip_difference_count": np.sum(bits(t) != bits(p)),
    }
    d.need(row.keys() == pred.keys() and all(
        (row[k] is None if v is None else row[k] is not None and abs(row[k]-v) < 1e-10) for k, v in pred.items()),
        "stored CPU metric not reproduced by actual actions")


def mean(seq):
    return float(np.mean(list(seq)))


def aggregate(rows, choices):
    groups = {}
    for point, exposure in product(d.POINTS, ("seen", "unseen", "all")):
        by_arm = {}
        for arm, tag in choices:
            block = [v for v in rows if (v["policy"], v["condition"], v["point"]) == (arm, tag, point)
                     and (exposure == "all" or v["seen_by_R3"] == (exposure == "seen"))]
            field = "schedule_aligned"
            by_arm[f"{arm}:{tag}"] = {
                "fork_cases": len({(v["task"], v["seed"]) for v in block}),
                "fixed_noise_predictions": len(block),
                "mean_arm_error_to_teacher_rad": mean(v[field]["arm_RMSE_to_success_rad"] for v in block),
                "mean_arm_error_to_parent_rad": mean(v[field]["arm_RMSE_to_failed_parent_rad"] for v in block),
                "mean_arm_parent_teacher_gap_rad": mean(v[field]["arm_parent_vs_teacher_RMSE_rad"] for v in block),
                "mean_grip_error_fraction": mean(v[field]["repair_grip_mismatch_count"] / (2*v["shared_postfork_actions"]) for v in block),
            }
        groups[f"{point}:{exposure}"] = by_arm
    per_fork = []
    for task, seed in sorted({(v["task"], v["seed"]) for v in rows}):
        block = [v for v in rows if v["policy"] == "R3" and (v["task"], v["seed"]) == (task, seed)]
        per_fork.append({"task": task, "seed": seed, "seen": block[0]["seen_by_R3"],
                         "exact_fork_25_action_R3_arm_error_by_tag": {
                             tag: mean(v["windows"]["25"]["arm_RMSE_to_success_rad"] for v in block
                                       if v["point"] == "at_fork" and v["condition"] == tag)
                             for tag in ("positive", "none", "negative")}})
    return groups, per_fork


def audit():
    reg_file = d.REG
    pred_path, result_path = d.OUT/"cpu-actions.npz", d.OUT/"results.json"
    reg, result = d.load(reg_file), d.load(result_path)
    d.need(reg == d.binding() and result["registration_sha256"] == d.sha(reg_file)
           and result["action_file_sha256"] == d.sha(pred_path) and not result["policy_eval_used"]
           and result["actor_updates"] == 0, "read-only probe changed after collection")
    rows = result["cases"]
    choices = [(arm, tag) for arm, (_, tags) in d.MODELS.items() for tag in tags]
    pairs = {(f["task"], f["seed"]): f for f in reg["forks"]}
    keys = {(r["task"], r["seed"], r["policy"], r["condition"], r["point"], r["noise_seed"]): r for r in rows}
    need = {(t, s, k, tag, p, noise) for (t, s), (k, tag), p, noise in product(pairs, choices, d.POINTS, d.ARM_SEEDS)}
    d.need(set(keys) == need and len(rows) == len(need), "incomplete exact pairing")
    with np.load(pred_path, allow_pickle=False) as pred:
        also = set()
        for (task, seed), f in pairs.items():
            pa, ch = [Path(f[k])/"execution.npz" for k in ("parent", "child")]
            with np.load(pa, allow_pickle=False) as p, np.load(ch, allow_pickle=False) as q:
                parent, teacher = p["actions"], q["actions"]
            for (arm, tag), point in product(choices, d.POINTS):
                label = f"{arm}_{tag}_{task}_{seed}_{point}"
                also.add(label)
                chunk = pred[label]
                d.need(chunk.shape == (len(d.ARM_SEEDS), 50, 16) and np.isfinite(chunk).all(), "malformed actuator prediction")
                frame = f["frame"] if point == "at_fork" else f["preceding_50_grid"]
                off = f["frame"] - frame
                shared = min(25, 50-f["offset_in_50_grid"])
                text = d.load(Path(f["parent"])/"manifest.json")["instruction"]
                for j, noise in enumerate(d.ARM_SEEDS):
                    r = keys[task, seed, arm, tag, point, noise]
                    d.need(r["query_frame"] == frame and r["teacher_onset_offset"] == off and r["shared_postfork_actions"] == shared
                           and r["seen_by_R3"] == f["in_R3_policy_training"]
                           and r["action_sha256"] == hashlib.sha256(chunk[j].tobytes()).hexdigest()
                           and r["token_text"].strip() == (text if tag == "none" else f"{text}\nAdvantage: {tag}"),
                           "CPU output lineage changed")
                    for k in d.WINDOWS:
                        verify_metric(r["windows"][str(k)], chunk[j, :k], parent[frame:frame+k], teacher[frame:frame+k])
                    verify_metric(r["schedule_aligned"], chunk[j, off:off+shared], parent[frame+off:frame+off+shared],
                                  teacher[frame+off:frame+off+shared])
        d.need(also == set(pred.files), "unknown actuator output")
    groups, case_groups = aggregate(rows, choices)
    return {"kind": "audited-train-only-cpu-correction-diagnostic-v1",
            "registration_sha256": d.sha(reg_file), "results_sha256": d.sha(result_path),
            "total_predictions": len(keys), "unique_training_branches": len(pairs), "sampling_tags": choices,
            "exact_actor_eval": False, "training_labels_written": False,
            "schedule_matched_groups": groups, "exact_fork_R3_by_case": case_groups,
            "limitations": ["Only six repairs; four teacher trajectories weren't used for R3 training.",
                            "Two paired noise draws per fork are not independent repair cases.",
                            "A different successful controller can use other actions; open-loop error is not a success count.",
                            "Do not change official schedule, rollout outcome, or selection from this diagnostic."]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    out = audit()
    if p.parse_args().write:
        d.save_once(d.OUT/"audit.json", out)
    else:
        print(json.dumps(out, indent=2))
