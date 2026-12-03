"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling."""
import argparse
import json
from pathlib import Path
import traceback
import time

import numpy as np
from collect_recap_rollouts import sha256, validate_saved_dataset, validate_observation


from iter_recap_repair import failure_evidence, validate_parent as validate_grasp_parent


def validate_parent(root):
    m = validate_grasp_parent(root)
    if m["task"] != "T3" or m["seed"] != 4022:
        raise ValueError("Residual experiment is restricted to failed TRAIN T3/4022")
    return m


def candidate_geometry(center, rotation, size):
    """Only the tipped pose neighborhood screened in the TRAIN-only CPU study."""
    center, rotation, size = map(np.asarray, (center, rotation, size))
    if (center.shape != (3,) or rotation.shape != (3, 3) or size.shape != (3,)
            or not all(np.isfinite(x).all() for x in (center, rotation, size))):
        return None
    axis = rotation[:, int(np.argmax(size))]
    reference = np.array([-.98108358, -.16361957, -.10346007])
    if (np.linalg.norm(center - [.6594268, .1999366, .7470674]) > .03
            or np.dot(axis, reference) < np.cos(.15)
            or abs(axis[2]) > .25 or np.dot(axis[:2], center[:2]) >= 0):
        return None
    close = np.array([-axis[1], axis[0], 0.])
    close /= np.linalg.norm(close)
    orient = np.column_stack([-close, -np.cross([0., 0., 1.], close), [0., 0., 1.]])
    half_z = float(np.abs(rotation[2]) @ (size / 2))
    grasp = center + .04 * axis
    grasp[2] = center[2] + max(0., half_z - .025)
    return grasp, orient, half_z


def pregrasp_gate(position_error, rotation_error):
    return bool(np.isfinite([position_error, rotation_error]).all()
                and 0 <= position_error <= .005 and 0 <= rotation_error <= .05)


def lift_gate(before_object, after_object, before_tcp, after_tcp):
    obj_delta = np.asarray(after_object) - np.asarray(before_object)
    tcp_delta = np.asarray(after_tcp) - np.asarray(before_tcp)
    return bool(np.isfinite(np.r_[obj_delta, tcp_delta]).all()
                and obj_delta[2] >= .03 and tcp_delta[2] >= .03
                and np.linalg.norm(obj_delta - tcp_delta) <= .02)


def reachability_screen(o, grasp, orient):
    """Same calibrated USD FK, bounded endpoint/descent screen; not collision proof."""
    import pinocchio as pin
    from kinematics import solve_arm
    r = o.env.model
    q = r.q_from_dict(dict(zip(o.env.names, o.env.get_q())))
    ids = np.array([r.model.joints[r.model.getJointId(f"left_arm_{i}")].idx_q
                    for i in range(7)])
    rows = []
    try:
        for dz in [.12, .10, .08, .06, .04, .02, 0.]:
            q, ep, er = solve_arm(r, "left", pin.SE3(orient, grasp + [0, 0, dz]),
                                  q, max_iters=250)
            margin = float(min(np.min(q[ids] - r.model.lowerPositionLimit[ids]),
                               np.min(r.model.upperPositionLimit[ids] - q[ids])))
            rows.append({"dz": dz, "position_error": ep, "rotation_error": er,
                         "joint_margin": margin})
        return all(pregrasp_gate(x["position_error"], x["rotation_error"])
                   and x["joint_margin"] > .05 for x in rows), rows
    finally:
        o.env.fk(o.env.get_q())  # Never leave solver FK in the live action controller.


def recovery_plan(o):
    import pinocchio as pin
    from oracle import size_of, basket_drop
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    o.notes["residual_gates"] = []

    def stop(reason):
        o.notes["residual_stop"] = reason
        o.desired["left"] = o.env.tcp("left")
        o.stage = "residual_rejected:" + reason
        while True:
            yield

    p, r = o.env.tcp("left")
    yield from o.grip("left", False, .5, stage="residual_open")
    yield from o.move("left", p + np.array([0., 0., .10]), r,
                      speed=.10, stage="residual_clear")
    center = o.env.object_center("ketchup")[:3]
    _, rotation = o.env.object_pose(o.env.success_key("ketchup"))
    geometry = candidate_geometry(center, rotation, size_of(o, "ketchup"))
    if geometry is None:
        yield from stop("pose_outside_calibration")
    grasp, orient, half_z = geometry
    reachable, rows = reachability_screen(o, grasp, orient)
    o.notes["residual_ik_screen"] = rows
    if not reachable:
        yield from stop("ik_screen_failed")
    yield from o.move("left", grasp + [0, 0, .12], orient,
                      stage="residual_approach")
    yield from o.move("left", grasp, orient, speed=.05, tol=.005,
                      settle=1.5, stage="residual_pregrasp")
    measured_p, measured_r = o.env.tcp("left")
    ep = float(np.linalg.norm(measured_p - grasp))
    er = float(np.linalg.norm(pin.log3(orient @ measured_r.T)))
    o.notes["residual_gates"].append({"gate": "pregrasp", "position_error": ep,
                                     "rotation_error": er, "pass": pregrasp_gate(ep, er)})
    if not pregrasp_gate(ep, er):
        yield from stop("pregrasp_failed")
    yield from o.grip("left", True, 1.2, stage="residual_grasp")
    before_object = o.env.object_center("ketchup")[:3].copy()
    before_tcp = o.env.tcp("left")[0].copy()
    yield from o.move("left", before_tcp + [0, 0, .08], orient,
                      speed=.06, stage="residual_lift_probe")
    after_object = o.env.object_center("ketchup")[:3].copy()
    after_tcp = o.env.tcp("left")[0].copy()
    lifted = lift_gate(before_object, after_object, before_tcp, after_tcp)
    o.notes["residual_gates"].append({"gate": "lift", "pass": lifted,
                                     "object_delta": (after_object-before_object).tolist(),
                                     "tcp_delta": (after_tcp-before_tcp).tolist()})
    if not lifted:
        yield from stop("lift_failed")
    basket = o.env.object_center("basket")
    yield from o.move("left", np.r_[after_tcp[:2], basket[3] + 2*half_z + .08],
                      orient, speed=.08, stage="residual_lift")
    # Recheck coupling after full lift, before any basket-directed motion.
    if not lift_gate(before_object, o.env.object_center("ketchup")[:3],
                     before_tcp, o.env.tcp("left")[0]):
        yield from stop("full_lift_failed")
    yield from basket_drop(o, "left", "ketchup", basket, orient)
    yield from o.home("left")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    m = validate_parent(a.parent)
    started = time.monotonic()
    final = a.output / "train" / m["task"] / ("seed-" + str(m["seed"]))
    pending = final.with_name(final.name + ".pending")
    if final.exists() or pending.exists():
        raise FileExistsError(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    pending.mkdir()
    import project_paths as paths
    paths.prepare_assets()
    import pinocchio  # noqa: F401
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    ds = None
    try:
        import rby1_format as R
        import sim_env
        from oracle import Oracle
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        env = sim_env.TaskEnv(app, m["task"], front_video_size=None)
        if sha256(env.scene) != m["scene_sha256"]:
            raise ValueError("Scene changed")
        horizon = json.loads((paths.ROOT / "vla_lab/eval_horizons.json").read_text())[m["task"]]
        if horizon != m["horizon"]:
            raise ValueError("Horizon changed")
        source = np.load(a.parent / "execution.npz", allow_pickle=False)
        env.reset(m["seed"])
        features = {k: {"dtype": "float32", "shape": (16,), "names": R.NAMES}
                    for k in ("action", "observation.state")}
        features.update({f"observation.images.{k}": {"dtype": "video", "shape": (*s, 3),
                         "names": ["height", "width", "channels"]} for k, s in R.IMAGE_SHAPES.items()})
        ds = LeRobotDataset.create(repo_id="local/ITER-REPAIR", root=pending / "dataset",
             fps=15, features=features, robot_type=R.ROBOT_TYPE, video_backend="pyav",
             vcodec="libsvtav1", image_writer_threads=3)
        states, actions, targets, times, history, stages = [], [], [], [], [], []
        teacher, boundary, proof = None, None, None
        obj = {"T1":"bowl", "T2":"bowl", "T3":"ketchup", "T8":"middle_bowl"}[m["task"]]
        arm_idx, _ = R._idx(env.names)
        success = False
        replay_error = 0.

        def observe():
            images, ts = env.capture()
            images = {k: np.ascontiguousarray(images[c]) for c, k in R.CAMERA_KEYS.items()}
            state = R.state16(env.get_q()[None], env.names)[0]
            validate_observation(state, images, R.IMAGE_SHAPES)
            return state, images, np.asarray(ts)

        for t in range(horizon):
            env.success.update()
            if env.success.success_original:
                success = True
                break
            state, images, ts = observe()
            env.fk(env.get_q())
            center = env.object_center(obj)
            tcp = env.tcp("left")[0]
            _, object_r = env.object_pose(env.success_key(obj))
            quat = pinocchio.Quaternion(object_r).coeffs()
            history.append([float(env.grip_open["left"]), *tcp, *center[:3],
                            *quat, float(env.time), float(np.linalg.norm(tcp - center[:3]))])
            if teacher is None:
                err = float(np.max(np.abs(state - source["states"][t])))
                replay_error = max(replay_error, err)
                if err > .05:
                    raise ValueError(f"Replay state diverged at {t}: {err}")
                if failure_evidence(history) is not None:
                    boundary = t
                    proof = failure_evidence(history)
                    teacher = Oracle(env)
                    env.fk(env.get_q())  # Oracle initializes target_pose; give recovery the measured FK again.
                    teacher.plan = recovery_plan(teacher)
            if teacher is None:
                action = source["actions"][t].copy()
                target = source["simulator_targets"][t].copy()
                env.target[:] = target
                env.grip_open["right"], env.grip_open["left"] = bool(action[14] > .5), bool(action[15] > .5)
            else:
                target = env.action(env.get_q(), teacher.step())
                action = np.r_[target[arm_idx], float(env.grip_open["right"]),
                               float(env.grip_open["left"])].astype(np.float32)
            ds.add_frame({"task": m["instruction"], "observation.state": state, "action": action,
                          **{f"observation.images.{k}": v for k, v in images.items()}})
            states.append(state.copy()); actions.append(action.copy())
            targets.append(target.copy()); times.append(ts.copy())
            stages.append(teacher.stage if teacher is not None else "parent_policy")
            env.apply(target)
        state, images, ts = observe()
        np.savez_compressed(pending / "terminal_observation.npz", state=state, camera_times=ts, **images)
        np.savez_compressed(pending / "execution.npz", states=states, actions=actions,
                            simulator_targets=targets, camera_times=times, diagnostics=np.asarray(history), stages=np.asarray(stages),
                            controller=np.asarray([int(boundary is not None and i >= boundary) for i in range(len(actions))], dtype=np.uint8))
        ds.save_episode(parallel_encoding=False)
        ds.finalize()
        validate_saved_dataset(pending / "dataset", states, actions, R.IMAGE_SHAPES)
        out = {**m, "episode_id": f"iter-ketchup-residual-v1-{m['task']}-{m['seed']}",
               "wall_seconds": time.monotonic()-started,
               "collector_kind": "iter_recap_ketchup_residual_v1", "action_source": "scripted_recovery", "prefix_actions": boundary,
               "success_original": success, "executed_actions": len(actions),
               "terminal_observation_index": len(actions), "official_steps": len(actions) + int(success),
               "actor_frame_indices": [0, len(actions)], "train_eligible": success and boundary is not None,
               "termination": "success_original" if success else "horizon",
               "parent": str(a.parent.resolve()), "parent_manifest_sha256": sha256(a.parent / "manifest.json"),
               "parent_execution_sha256": sha256(a.parent / "execution.npz"),
               "failure_proof": proof, "max_replay_state_error": replay_error,
               "collector_sha256": sha256(__file__),
               "detector_source_sha256": sha256(Path(__file__).with_name("iter_recap_repair.py")),
               "recovery_witnesses": teacher.notes if teacher is not None else {},
               "diagnostic_columns": ["grip_open", "tcp_x", "tcp_y", "tcp_z", "obj_x", "obj_y", "obj_z", "qx", "qy", "qz", "qw", "time", "distance"], "no_reset_after_takeover": True}
        out["source_controller_segments"] = ([{"start":0, "stop":boundary, "owner":"autonomous_policy"},
                {"start":boundary, "stop":len(actions), "owner":"scripted_recovery"}]
                if boundary is not None else [{"start":0, "stop":len(actions), "owner":"autonomous_policy"}])
        out["correction_verified"] = bool(success and boundary is not None)
        (pending / "manifest.json").write_text(json.dumps(out, indent=2))
        ds.stop_image_writer(); ds = None
        pending.rename(final)
        print("AUTO_RECOVERY_EPISODE", final, success, boundary, flush=True)
    except BaseException as exc:
        (pending / "error.json").write_text(json.dumps({"usable": False, "error": repr(exc),
                                                       "traceback": traceback.format_exc()}))
        traceback.print_exc()
        raise
    finally:
        if ds is not None:
            ds.stop_image_writer()
        app.close()


if __name__ == "__main__":
    main()
