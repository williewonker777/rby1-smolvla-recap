"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling."""
import argparse
import json
from pathlib import Path
import traceback
import time

import numpy as np
from collect_recap_rollouts import sha256, validate_saved_dataset, validate_observation


def validate_parent(root):
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text())
    if (m["split"] != "train" or m["train_eligible"] is not True
            or m["success_original"] is not False or m["action_source"] != "autonomous_policy"
            or not 4020 <= m["seed"] <= 4029 or m["task"] not in ("T1", "T2", "T3", "T8")
            or m.get("policy", {}).get("sha256") != "c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061"
            or m.get("termination") != "horizon" or m.get("executed_actions") != m.get("horizon")
            or root.name.endswith(".pending")):
        raise ValueError("Require completed failed training-only autonomous T1/T2/T3 parent")
    return m


def failure_evidence(history):
    """Certify an attempted grasp followed by an empty measured retreat.

    Supports a missed approach within 25cm, not only contact-range misses.
    No time-only takeover: sustained closed command AND measured TCP retreat
    AND the object staying below its initial lift height are all required.
    """
    h = np.asarray(history, dtype=float)
    if h.ndim != 2 or h.shape[1] != 13 or not np.isfinite(h).all():
        return None
    if len(h) < 9 or np.max(h[:, 6] - h[0, 6]) >= .03:
        return None  # Already lifted: do not destroy partial transport progress.
    for window in range(8, min(50, len(h)-1)+1):
        part = h[-window-1:]
        if (np.all(part[:, 0] == 0) and part[0, 12] < .25
                and part[-1, 6] - part[0, 6] < .015
                and part[-1, 3] - part[0, 3] > .04
                and part[-1, 12] - part[0, 12] > .025):
            return {"rule": "iter_repair_empty_grasp_retreat_v1",
                    "window": window, "initial_object_z": float(h[0, 6]),
                    "max_object_rise": float(np.max(h[:, 6]-h[0, 6])),
                    "history": part.tolist()}
    return None


def recovery_plan(o):
    p, r = o.env.tcp("left")
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    yield from o.grip("left", False, .5, stage="recovery_open")
    yield from o.move("left", p + np.array([0., 0., .10]), r,
                      speed=.10, stage="recovery_clear")
    if o.task in ("T1", "T2", "T8"):
        from oracle import PLANS
        yield from PLANS[o.task](o)
        return
    # TaskEnv's top estimate assumes upright geometry; project oriented extents.
    from oracle import size_of, vertical, basket_drop
    center = o.env.object_center("ketchup")[:3]
    _, rotation = o.env.object_pose(o.env.success_key("ketchup"))
    size = size_of(o, "ketchup")
    half_z = float(np.abs(rotation[2]) @ (size / 2))
    long_axis = rotation[:, int(np.argmax(size))]
    if abs(long_axis[2]) < .7:
        closing = np.array([-long_axis[1], long_axis[0], 0.])
        grasp_z = center[2] + max(0., half_z - .025)
    else:
        closing = rotation[:, int(np.argmin(size))].copy()
        closing[2] = 0.
        grasp_z = center[2] + half_z - .03
    if np.linalg.norm(closing) < 1e-6:
        closing = np.array([1., 0., 0.])
    orient = vertical(o, "left", closing)
    grasp = np.r_[center[:2], grasp_z]
    yield from o.move("left", grasp + np.array([0., 0., .12]), orient,
                      stage="recovery_approach")
    yield from o.move("left", grasp, orient, speed=.05, tol=.005,
                      settle=1.5, stage="recovery_pregrasp")
    yield from o.grip("left", True, 1.2, stage="recovery_grasp")
    basket = o.env.object_center("basket")
    yield from o.move("left", np.r_[grasp[:2], basket[3] + 2*half_z + .08],
                      orient, speed=.08, stage="recovery_lift")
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
        out = {**m, "episode_id": f"iter-repair-v1-{m['task']}-{m['seed']}",
               "wall_seconds": time.monotonic()-started,
               "collector_kind": "iter_recap_repair_v1", "action_source": "scripted_recovery", "prefix_actions": boundary,
               "success_original": success, "executed_actions": len(actions),
               "terminal_observation_index": len(actions), "official_steps": len(actions) + int(success),
               "actor_frame_indices": [0, len(actions)], "train_eligible": success and boundary is not None,
               "termination": "success_original" if success else "horizon",
               "parent": str(a.parent.resolve()), "parent_manifest_sha256": sha256(a.parent / "manifest.json"),
               "parent_execution_sha256": sha256(a.parent / "execution.npz"),
               "failure_proof": proof, "max_replay_state_error": replay_error,
               "collector_sha256": sha256(__file__),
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
