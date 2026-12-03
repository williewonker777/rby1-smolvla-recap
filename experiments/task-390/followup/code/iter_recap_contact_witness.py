"""Read-only TRAIN T4/4025 diagnostic target replay; never creates training data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_source(path):
    path = Path(path)
    m = json.loads((path / "manifest.json").read_text())
    if (m.get("split") != "train" or m.get("task") != "T4" or m.get("seed") != 4025
            or m.get("success_original") is not False
            or m.get("collector_kind") != "iter_recap_drawer_followup_v1"
            or m.get("prefix_actions") != 186 or m.get("horizon") != 516
            or m.get("action_source") != "scripted_recovery"
            or m.get("executed_actions") != 516):
        raise ValueError("Require the failed TRAIN T4/4025 partial-drawer followup")
    z = np.load(path / "execution.npz", allow_pickle=False)
    for key, width in [("states", 16), ("actions", 16), ("simulator_targets", 18),
                       ("diagnostics", 13)]:
        if z[key].shape != (516, width) or not np.isfinite(z[key]).all():
            raise ValueError("Invalid replay array " + key)
    if len(z["fixture_context"]) != 516:
        raise ValueError("Missing fixture context")
    return m, z


def contact_rows(headers, data, decode):
    """Keep full robot/scene paths, including fingers discarded by scene_contact."""
    rows = []
    for h in headers:
        a, b = str(decode(h.actor0)), str(decode(h.actor1))
        ra, rb = a.startswith("/World/Robot/"), b.startswith("/World/Robot/")
        if ra == rb:
            continue
        robot, scene = (a, b) if ra else (b, a)
        impulses = [float(np.linalg.norm(np.asarray(data[i].impulse)))
                    for i in range(h.contact_data_offset,
                                   h.contact_data_offset + h.num_contact_data)]
        if not impulses or not np.isfinite(impulses).all() or max(impulses) <= 0:
            continue
        rows.append({"robot": robot, "scene": scene,
                     "drawer001": "Drawer001" in scene,
                     "finger": "ee_finger" in robot,
                     "max_impulse": max(impulses), "contact_count": len(impulses)})
    return rows


def alignment(actual, expected, travel, expected_travel, tcp, expected_tcp):
    errors = {"state_max_abs": float(np.max(np.abs(actual-expected))),
              "drawer_abs_m": float(abs(travel-expected_travel)),
              "tcp_error_m": float(np.linalg.norm(tcp-expected_tcp))}
    errors["pass"] = bool(np.isfinite(list(errors.values())).all()
                         and errors["state_max_abs"] <= .005
                         and errors["drawer_abs_m"] <= .001
                         and errors["tcp_error_m"] <= .002)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file, not dataset root")
    args = parser.parse_args()
    m, source = validate_source(args.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse reuse before any simulator initialization.
    output = args.output.open("x")
    result = {"kind": "iter_recap_contact_witness_v1", "diagnostic_only": True,
              "train_eligible": False, "new_training_labels": False,
              "source_manifest_sha256": digest(args.parent/"manifest.json"),
              "source_execution_sha256": digest(args.parent/"execution.npz"),
              "collector_sha256": digest(__file__), "source": str(args.parent.resolve()),
              "status": "initializing", "frames": [], "explicit_scene_reset_count": 0}
    app = None
    subscription = None
    try:
        import project_paths as paths
        paths.prepare_assets()
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "width": 1440, "height": 900,
                             "renderer": "RayTracedLighting"})
        import sim_env
        import rby1_format as R
        from pxr import PhysicsSchemaTools
        from omni.physx import get_physx_simulation_interface
        result["sim_env_sha256"] = digest(sim_env.__file__)
        env = sim_env.TaskEnv(app, "T4", front_video_size=None)
        if digest(env.scene) != m["scene_sha256"]:
            raise ValueError("Scene hash mismatch")
        env.reset(4025)
        result["explicit_scene_reset_count"] = 1
        raw = []

        def on_contacts(headers, data):
            raw.extend(contact_rows(headers, data, PhysicsSchemaTools.intToSdfPath))

        subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
        contexts = [json.loads(x) for x in source["fixture_context"]]

        def measure(index):
            q = env.get_q()
            env.fk(q)
            state = R.state16(q[None], env.names)[0]
            travel = env.drawer_travel("Drawer001")
            err = alignment(state, source["states"][index], travel,
                            contexts[index]["progress"], env.tcp("left")[0],
                            source["diagnostics"][index, 1:4])
            return {"source_state_index": index, "alignment": err, "drawer_travel": travel,
                    "finger_joints": {s: {env.names[i]: float(q[i]) for i in env.fingers[s]}
                                      for s in ("left", "right")}}

        for t in range(246):
            env.success.update()  # Same official observation update; not a new success label.
            before = measure(t)
            if not before["alignment"]["pass"]:
                result["status"] = "alignment_failed_before"
                result["failed_measurement"] = before
                break
            target = source["simulator_targets"][t].copy()
            action = source["actions"][t]
            env.target[:] = target
            env.grip_open["right"] = bool(action[14] > .5)
            env.grip_open["left"] = bool(action[15] > .5)
            raw.clear()
            env.apply(target)
            after = measure(t+1)
            result["frames"].append({"action_index": t, "before": before, "after": after,
                                     "raw_contacts": list(raw),
                                     "scene_contact": [{"robot": k[0], "scene": k[1], "max_impulse": v}
                                                       for k, v in env.scene_contact.items()]})
            if not after["alignment"]["pass"]:
                result["status"] = "alignment_failed_after"
                break
        else:
            result["status"] = "aligned_diagnostic_complete"
        result["raw_drawer_contacts"] = sum(c["drawer001"] for f in result["frames"]
                                            for c in f["raw_contacts"])
        result["raw_finger_drawer_contacts"] = sum(c["drawer001"] and c["finger"]
                                                   for f in result["frames"] for c in f["raw_contacts"])
        result["contact_absence_means"] = "No reported event; not proof of collision absence"
    except BaseException as exc:
        result["status"] = "error"
        result["error"] = repr(exc)
        raise
    finally:
        # Keep subscription alive through replay, release before closing the simulator.
        if subscription is not None:
            del subscription
        json.dump(result, output, indent=2)
        output.close()
        if app is not None:
            app.close()
    print(result["status"], args.output)


if __name__ == "__main__":
    main()
