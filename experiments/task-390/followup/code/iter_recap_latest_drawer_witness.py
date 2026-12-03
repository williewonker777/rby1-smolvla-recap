"""Exact frozen R3 TRAIN T4/4030 diagnostic replay; no teacher or training labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import iter_recap_contact_witness as contact_helper
from iter_recap_contact_witness import digest, contact_rows

POLICY_SHA = "a0f4e44b77334fdea30381b791d1f224b4429f5afd7b48b61b609ff650655968"
SOURCE_HASHES = {
    "manifest.json": "4a86d70e4f482299cad8b980d36ef1db1cc72594a57ebc453be923058105d7c9",
    "execution.npz": "43a5e27f8241300b066af70dfc55306e670aac36589e1a084a01e28918aa485d",
    "terminal_observation.npz": "a8848c1390905886e3aaacc7817b9bbd9cd7eb074170bdf518bf7eb92fda30d7",
}


def validate_identity(m):
    if (m.get("split") != "train" or m.get("task") != "T4" or m.get("seed") != 4030
            or m.get("train_eligible") is not True or m.get("success_original") is not False
            or m.get("action_source") != "autonomous_policy"
            or m.get("episode_id") != "recap-train-T4-seed-4030"
            or m.get("policy", {}).get("sha256") != POLICY_SHA
            or m.get("horizon") != 516 or m.get("executed_actions") != 516
            or m.get("fps") != 15 or m.get("termination") != "horizon"):
        raise ValueError("Require exact frozen R3 failed TRAIN T4/4030")


def validate_source(path):
    path = Path(path)
    for name, expected in SOURCE_HASHES.items():
        if digest(path/name) != expected:
            raise ValueError("Frozen source hash mismatch: " + name)
    m = json.loads((path/"manifest.json").read_text())
    validate_identity(m)
    z = np.load(path/"execution.npz", allow_pickle=False)
    terminal = np.load(path/"terminal_observation.npz", allow_pickle=False)["state"]
    for key, width in [("states", 16), ("actions", 16), ("simulator_targets", 18)]:
        if z[key].shape != (516, width) or not np.isfinite(z[key]).all():
            raise ValueError("Invalid replay array " + key)
    if terminal.shape != (16,) or not np.isfinite(terminal).all():
        raise ValueError("Invalid terminal state")
    return m, z, terminal


def state_gate(actual, expected):
    if np.shape(actual) != (16,) or np.shape(expected) != (16,):
        return {"pass": False, "state_max_abs": None}
    error = float(np.max(np.abs(np.asarray(actual)-expected)))
    return {"pass": bool(np.isfinite(error) and error <= .005), "state_max_abs": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New diagnostic JSON file")
    args = parser.parse_args()
    m, source, terminal = validate_source(args.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = args.output.open("x")
    result = {"kind": "iter_recap_latest_drawer_witness_v1", "diagnostic_only": True,
              "train_eligible": False, "new_training_labels": False, "policy_sha256": POLICY_SHA,
              "source_hashes": SOURCE_HASHES, "source_episode_id": m["episode_id"],
              "source_nonce": m.get("nonce"), "nonce_note": "Parent has no nonce; exact triple SHA pins source",
              "source": str(args.parent.resolve()), "collector_sha256": digest(__file__),
              "contact_helper_sha256": digest(contact_helper.__file__),
              "status": "initializing", "frames": [], "explicit_scene_reset_count": 0,
              "fixture_alignment": "Unavailable in source; new fixture channels are observations, not replay proofs"}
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
        for module, key in [(sim_env, "vla_lab/scripts/sim_env.py"),
                            (R, "scripts/rby1_format.py")]:
            if digest(module.__file__) != m["sources_sha256"][key]:
                raise ValueError("Source runtime changed: " + key)
        env = sim_env.TaskEnv(app, "T4", front_video_size=None)
        if digest(env.scene) != m["scene_sha256"] or list(env.names) != m["joint_names"]:
            raise ValueError("Scene or joint ordering changed")
        env.reset(4030)
        result["explicit_scene_reset_count"] = 1
        raw = []

        def on_contacts(headers, data):
            raw.extend(contact_rows(headers, data, PhysicsSchemaTools.intToSdfPath))

        subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)

        def measure(index):
            q = env.get_q()
            env.fk(q)
            state = R.state16(q[None], env.names)[0]
            expected = source["states"][index] if index < 516 else terminal
            handle, tcp = env.handle_point("Drawer001"), env.tcp("left")[0]
            return {"source_state_index": index, "alignment": state_gate(state, expected),
                    "drawer_travel": float(env.drawer_travel("Drawer001")),
                    "handle": handle.tolist(), "tcp": tcp.tolist(),
                    "tcp_handle_distance": float(np.linalg.norm(tcp-handle)),
                    "grip_open": {s: bool(env.grip_open[s]) for s in ("left", "right")},
                    "measured_joint_positions": q.tolist(),
                    "finger_joints": {s: {env.names[i]: float(q[i]) for i in env.fingers[s]}
                                      for s in ("left", "right")}}

        for t in range(516):
            env.success.update()  # Unchanged official update, no diagnostic relabel.
            before = measure(t)
            if not before["alignment"]["pass"]:
                result["status"] = "alignment_failed_before"
                result["failed_measurement"] = before
                break
            target = source["simulator_targets"][t].copy()
            action = source["actions"][t]
            env.target[:] = target
            env.grip_open["right"], env.grip_open["left"] = bool(action[14] > .5), bool(action[15] > .5)
            raw.clear()
            env.apply(target)
            after = measure(t+1)
            result["frames"].append({"action_index": t, "applied_target": target.tolist(),
                                     "grip_open_command": {"right": bool(action[14] > .5),
                                                           "left": bool(action[15] > .5)},
                                     "before": before, "after": after, "raw_contacts": list(raw),
                                     "scene_contact": [{"robot": k[0], "scene": k[1], "max_impulse": v}
                                                       for k, v in env.scene_contact.items()]})
            if not after["alignment"]["pass"]:
                result["status"] = "alignment_failed_after"
                break
        else:
            result["status"] = "aligned_diagnostic_complete"
        result["raw_drawer_contacts"] = sum(c["drawer001"] for f in result["frames"] for c in f["raw_contacts"])
        result["contact_absence_means"] = "No reported event; not proof of collision absence"
    except BaseException as exc:
        result["status"] = "error"
        result["error"] = repr(exc)
        raise
    finally:
        if subscription is not None:
            del subscription
        json.dump(result, output, indent=2)
        output.close()
        if app is not None:
            app.close()
    print(result["status"], args.output)


if __name__ == "__main__":
    main()
