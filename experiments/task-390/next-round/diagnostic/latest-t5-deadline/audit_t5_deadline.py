"""Exact TRAIN replay audit for T5's original pre-action success deadline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

N = Path(__file__).resolve().parents[2]
E = N.parent
W = (E/"../../workspaces/task-387-rby1-smolvla-recap").resolve()
P = W/"lightwheel_rby1_transfer"
PARENT = E/"followup/next-behavior/autonomous/train/T5/seed-4031"
REPLAY = N/"repairs/train/T5/seed-4031"
RECEIPT = N/"replay-audits/T5-4031.json"
OUT = Path(__file__).with_name("audit.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(x):
    return json.loads(x.read_text())


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def deadline(absolute_door, horizon, dt, lower_degrees, upper_degrees):
    q = np.asarray(absolute_door, dtype=float)
    need(q.shape == (horizon,) and np.isfinite(q).all() and np.min(q) >= 0 and lower_degrees == 0
         and upper_degrees > lower_degrees and dt > 0, "invalid native angle or clock")
    open_threshold = np.deg2rad(lower_degrees + .6*(upper_degrees-lower_degrees))
    opportunity = np.flatnonzero(q >= open_threshold)
    latch_checks = int(1/dt/2)
    need(1 <= latch_checks <= horizon, "unexpected official latch window")
    earliest = int(opportunity[0]) if len(opportunity) else None
    optimistic = 0 if earliest is None else horizon-earliest
    return dict(open_threshold_degrees=float(np.degrees(open_threshold)), earliest_angle_gate_index=earliest,
                latest_feasible_raw_success_index=horizon-latch_checks,
                remaining_optimistic_check_count=optimistic, original_required_check_count=latch_checks,
                success_impossible_even_with_instant_hand_clearance=optimistic<latch_checks)


def audit():
    reg = load(N/"repair-registration.json")
    x, a, m = load(RECEIPT), load(PARENT/"manifest.json"), load(REPLAY/"manifest.json")
    exe, saved = PARENT/"execution.npz", REPLAY/"execution.npz"
    need(x["task"] == a["task"] == m["task"] == "T5" and x["seed"] == a["seed"] == m["seed"] == 4031
         and a["split"] == m["split"] == "train" and x["original_success"] is a["success_original"] is m["success_original"] is False
         and x["cut"] is m["prefix_actions"] is None and x["teacher_actions"] == 0 and x["error"] == 0
         and a["executed_actions"] == a["horizon"] == m["executed_actions"] == 812
         and m["parent_manifest_sha256"] == sha(PARENT/"manifest.json") and m["parent_execution_sha256"] == sha(exe)
         and x["files_sha256"]["execution.npz"] == sha(saved)
         and x["repair_registration_sha256"] == sha(N/"repair-registration.json")
         and any(v["task"] == "T5" and v["seed"] == 4031 and v["run_teacher"] for v in reg["decisions"]),
         "not the metered no-takeover failure")
    with np.load(exe, allow_pickle=False) as p, np.load(saved, allow_pickle=False) as r:
        for k in ("states", "actions", "simulator_targets"):
            need(np.array_equal(p[k], r[k]), "changed actual original trace")
        q = np.asarray([json.loads(c)["progress"] for c in r["fixture_context"]], float)
        h = r["diagnostics"]
    scene = P/"environments/T05.usd"
    runs = P/"scripts/success_original.py"
    original = P/"scripts/vendor/original_predicates.py"
    need(a["scene_sha256"] == sha(scene), "wrong T5 fixture geometry")
    need("self.context._success_count = int(1 / self.world.get_physics_dt() / 2)" in runs.read_text()
         and "self._success_cache += self._success_flag.int()" in original.read_text()
         and "self.microwave.is_open(env, th=0.6)" in original.read_text(), "original terminal semantics changed")
    sys.path.insert(0, str(P/"usd_deps"))
    from pxr import Usd
    stage = Usd.Stage.Open(str(scene))
    [joint] = [k for k in stage.Traverse() if k.GetTypeName() == "PhysicsRevoluteJoint" and "microjoint" in k.GetName().lower()]
    lower, upper = (float(joint.GetAttribute(f"physics:{s}Limit").Get()) for s in ("lower", "upper"))
    t = deadline(q, len(q), a["physics_dt"], lower, upper)
    t.update(kind="read-only-original-T5-success-deadline-v1", task="T5", seed=4031, train_only=True,
             no_new_labels=True, actual_applied_original_commands=len(q), official_success=False,
             horizon=len(q), physics_dt=a["physics_dt"], joint_path=str(joint.GetPath()), joint_limit_degrees=[lower, upper],
             optimistic_bound="Dropping both-hand distance/contact conditions can only move the earliest possible raw success earlier. "
                              "Count at most one update per pre-action frame, none after horizon.",
             final_measured_door_degrees=float(np.degrees(q[-1])),
             final_measured_right_tcp_to_handle_m=float(h[-1, 12]),
             selected_stalled_degrees={str(i): float(np.degrees(q[i])) for i in (650, 700)},
             physics_trial_added=False, input_sha256={str(f): sha(f) for f in (exe, saved, scene, runs, original, RECEIPT)})
    return t


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    data = json.dumps(audit(), indent=2, sort_keys=True) + "\n"
    if p.parse_args().write:
        with OUT.open("x") as f:
            f.write(data)
    else:
        print(data, end="")
