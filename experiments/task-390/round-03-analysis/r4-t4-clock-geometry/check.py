"""Fixed prior geometry proxy on true T4 TRAIN decision frames; never runs physics."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
N = E / "next-round"
GEOM = N / "diagnostic/latest-t4-geometry/witness.py"
REF = N / "code/iter_recap_latest_drawer_repair.py"
INDEX = E / "round-03-repairs/repair-index.json"
CASE = (4037, 4038)
CLOCK = 200
SEED4030_NEIGHBORHOOD = 0.10433662682771683
STEPS_REMAINING = 516 - CLOCK
DRAWER_HANDLE_COLLIDER = "StorageFurniture136_Drawer001_Collider1_m"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not a JSON number or flag: {type(value)}")


def write(p, value):
    encoded = json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=numpy_scalar)
    with p.open("x") as f:
        f.write(encoded+"\n")


def load_geometry():
    spec = importlib.util.spec_from_file_location("r5_diagnostic_frozen_t4_geometry", GEOM)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def parent_arrays(seed, scene_sha):
    audit = E / "round-03-repairs" / "audits" / f"T4-{seed}.json"
    a = load(audit)
    index = load(INDEX)
    need(a in index["records"] and a["task"] == "T4" and a["seed"] == seed and index["complete"] is True
         and a["cut"] is None and a["teacher_actions"] == 0 and a["original_success"] is False
         and a["error"] == 0.0 and a["disposition"] == "excluded_no_takeover", "not an actual no-takeover TRAIN replay")
    p, c = (Path(a[k]) for k in ("parent", "child"))
    pr, cr = p / "execution.npz", c / "execution.npz"
    pm, cm = p / "manifest.json", c / "manifest.json"
    mp, mc = load(pm), load(cm)
    need(mp["scene_sha256"] == mc["scene_sha256"] == scene_sha
         and mp["split"] == mc["split"] == "train" and mp["seed"] == mc["seed"] == seed
         and mp["task"] == mc["task"] == "T4" and mp["n_action_steps"] == mc["n_action_steps"] == 50
         and mp["success_original"] is mc["success_original"] is False
         and mc["parent_manifest_sha256"] == sha(pm) and mc["parent_execution_sha256"] == sha(pr)
         and a["files_sha256"]["execution.npz"] == sha(cr)
         and a["files_sha256"]["manifest.json"] == sha(cm), "exact scene, lineage, or source drift")
    with np.load(pr, allow_pickle=False) as q, np.load(cr, allow_pickle=False) as z:
        need(all(np.array_equal(z[k], q[k]) for k in ("states", "actions", "simulator_targets", "camera_times"))
             and not z["controller"].any() and len(z["actions"]) == 516, "different behavior from original parent")
        h = z["diagnostics"].copy()
        ctx = [json.loads(s) for s in z["fixture_context"]]
        state = z["states"].copy()
        targets = z["simulator_targets"].copy()
    need(h.shape == (516, 13) and state.shape == (516, 16)
         and len(ctx) == 516 and np.isfinite(h).all() and np.isfinite(state).all(), "physical evidence missing")
    return state, h, ctx, targets, dict(
        seed=seed, replay_audit_sha256=sha(audit), parent_execution_sha256=sha(pr), replay_sha256=sha(cr),
        parent_manifest_sha256=sha(pm), replay_manifest_sha256=sha(cm),
        exact_parent_controls_replayed=516, train_only=True)


def validate_true_clock(h, ctx, t):
    """Only reevaluate the proven released-stall conditions, without opening or simulating."""
    need(t == CLOCK and t % 50 == 0 and 516-t >= 240, "not planned native decision")
    v = np.array([c["progress"] for c in ctx], dtype=float)
    need(np.isfinite(v).all() and .110 <= v[t] < .115 and np.ptp(v[t-20:t+1]) <= .003
         and np.all(h[t-20:t+1, 0] == 1.0)
         and h[t, 12] >= .12 and ctx[t].get("official_open") is False,
         "not a true observed near-threshold plateau")
    witnessed_near = np.flatnonzero((h[:t+1, 0] == 0.) & (h[:t+1, 12] < .06))
    need(len(witnessed_near) > 0, "missing previous near-hand observation")
    touch = int(witnessed_near[0])
    need(v[t]-v[touch] >= .020 and h[t,12]-h[touch,12] >= .08,
         "missing previous contact-range and retreat evidence")
    return v


def summarize(output):
    colors = {}
    for aperture in (.040, .045, .050):
        rows = [row for node in output["path"] for row in node["proxy_apertures"]
                if row["proxy_aperture_m"] == aperture]
        need(len(rows) == 40, "not exact standard 40 pose proxy check")
        colors[f"{aperture:.3f}"] = dict(
            clear_1mm=sum(not x["hits_1mm"] for x in rows),
            clear_2mm=sum(not x["hits_2mm"] for x in rows))
    close = output["closing_geometric_samples"]
    closing_nonhandle_contacts = {
        f'{r["proxy_aperture_m"]:.3f}': [hit for hit in r["hits"] if hit[1] != DRAWER_HANDLE_COLLIDER]
        for r in close
    }
    return dict(
        proxy_approach_counts=colors,
        sampled_closing_hits=close,
        closing_contacts_excluding_historical_handle_collider=closing_nonhandle_contacts,
        conservative_path_robust_at_all_tested_apertures=all(x["clear_2mm"] == 40 for x in colors.values()),
        max_pose_position_error_m=max(x["position_error_m"] for x in output["path"]),
        max_pose_rotation_error_rad=max(x["rotation_error_rad"] for x in output["path"]),
    )


def main():
    helper = load_geometry()
    scene = helper.paths.ROOT / "environments/T04.usd"
    ss = sha(scene)
    source = dict(geometry_proxy_source_sha256=sha(GEOM), actual_previous_geometry_plan_sha256=sha(REF),
                  script_sha256=sha(Path(__file__)), scene_path=str(scene), scene_sha256=ss,
                  source_index_sha256=sha(INDEX))
    all_inputs, arrays = [], {}
    for seed in CASE:
        a, h, c, targets, binding = parent_arrays(seed, ss)
        v = validate_true_clock(h, c, CLOCK)
        arrays[seed] = (a, h, c, targets, v)
        all_inputs.append(binding)
    write(HERE/"inputs.json", dict(
        kind="t4-grid-fixed-prior-geometry-prechoice-v1", source=source, cases=all_inputs,
        exact_original_decision=CLOCK, fixed_pose=dict(beta_degrees=40,gamma_degrees=40,
        handle_offset_m=[-.020, -.010, .010]), no_adaptive_pose_search=True,
        direct_physical_launch_authorization=False, only_after_verified_rejection_for_future_run=True,
        no_evaluation_input=True))
    g = helper.Geometry()
    results=[]
    for seed in CASE:
        x, h, ctx, targets, v = arrays[seed]
        r = helper.candidate(g, x, h, v, CLOCK)
        s = summarize(r)
        # This is the known historical pilot's calibrated condition, not a
        # range we are changing here.
        prior_progress_neighborhood_match = bool(abs(v[CLOCK] - SEED4030_NEIGHBORHOOD) <= .002)
        need(not prior_progress_neighborhood_match, "unexpected change in historical pilot applicability")
        results.append(dict(
            seed=seed, task="T4", first_actual_native_query_for_this_probe=CLOCK,
            state_measured_TCP_m=h[CLOCK,1:4].tolist(), retained_open_gripper_command=targets[CLOCK,14:].tolist(),
            official_open=False, measured_drawer_m=float(v[CLOCK]),
            historical_4030_launch_progress_neighborhood_matches=prior_progress_neighborhood_match,
            fixed_prior_pose_static_proxy=r, proxy_summary=s, remaining_original_actions=STEPS_REMAINING))
    out=HERE/"static-clock-geometry.json"
    write(out, dict(kind="t4-real-TRAIN-native-grid-fixed-prior-static-geometry-v1",
        inputs_sha256=sha(HERE/"inputs.json"), new_corrections_or_successes=0, source=source, cases=results,
        no_live_finger_or_force_measurement=True, drawer_and_left_hand_mesh_subset_only=True,
        physical_recovery_not_launched_or_eligible=True, evaluation_data_used=False))
    for row in results:
        r, s = row["fixed_prior_pose_static_proxy"], row["proxy_summary"]
        print(row["seed"], row["measured_drawer_m"], "t200 IK errors", r["endpoint_position_error_m"],
              r["endpoint_rotation_error_rad"], "proxy clear", s["proxy_approach_counts"])
    print("STATIC TRAIN proxy SHA",sha(out))


if __name__ == "__main__":
    main()
