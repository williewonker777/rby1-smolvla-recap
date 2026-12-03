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
            or not 4020 <= m["seed"] <= 4029 or m["task"] not in ("T4", "T5", "T6", "T10")
            or m.get("policy", {}).get("sha256") != "c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061"
            or m.get("termination") != "horizon" or m.get("executed_actions") != m.get("horizon")
            or root.name.endswith(".pending")):
        raise ValueError("Require completed failed training-only autonomous T1/T2/T3 parent")
    return m


def fixture_progress(env):
    if env.task == "T4":
        return env.drawer_travel("Drawer001")
    matches = [float(v) for key in env.success.arts
               for name, v in env.fixture_joints(key).items()
               if ("microjoint" in name if env.task == "T5" else "knob" in name.lower())]
    if len(matches) != 1:
        raise ValueError("Ambiguous fixture progress joint")
    return abs(matches[0])


def deposited(center, basket):
    # Conservative geometric proxy, NOT the task-success label.
    return bool(np.linalg.norm(np.asarray(center)[:2]-np.asarray(basket)[:2]) < .045
                and basket[2]-.12 < center[2] < basket[3]+.10)


def observe_target(env, history):
    """Rows share the 13-column geometric trace contract; fixture progress extra."""
    task = env.task
    side = "right" if task == "T5" else "left"
    if task == "T10":
        basket = env.object_center("basket")
        first = env.object_center("alphabet_soup")
        obj = "tomato_sauce" if deposited(first, basket) else "alphabet_soup"
        side = "right" if obj == "tomato_sauce" else "left"
        center = env.object_center(obj)[:3]
        _, rotation = env.object_pose(env.success_key(obj))
        import pinocchio
        quat = pinocchio.Quaternion(rotation).coeffs()
        progress = int(deposited(first, basket))
    else:
        obj = {"T4":"Drawer001","T5":"Microwave089_door","T6":"knob"}[task]
        center = env.knob_center() if task == "T6" else env.handle_point(obj)
        quat = np.array([0.,0.,0.,1.])
        progress = fixture_progress(env)
    tcp = env.tcp(side)[0]
    row = [float(env.grip_open[side]), *tcp, *center, *quat, float(env.time),
           float(np.linalg.norm(tcp-center))]
    return row, dict(object=obj, side=side, progress=float(progress))


def failure_evidence(history, contexts, task):
    if len(history) < 13:
        return None
    h = np.asarray(history, dtype=float)
    if h.ndim != 2 or h.shape[1] != 13 or not np.isfinite(h).all():
        return None
    for window in range(12,min(50,len(h)-1)+1):
        part = h[-window-1:]; ctx = contexts[-window-1:]
        if len({c["object"] for c in ctx}) != 1 or not np.all(part[:,0] == 0):
            continue
        motion = np.linalg.norm(part[-1,1:4]-part[0,1:4])
        retreat = part[-1,12]-part[0,12]
        progress = np.asarray([c["progress"] for c in ctx])
        if task == "T10":
            stalled = part[-1,6]-part[0,6] < .015 and part[-1,3]-part[0,3] > .04
        else:
            # Only near-original fixture state; do not reset/repeat a progressed stage.
            threshold = .035 if task == "T4" else .08
            stalled = np.max(progress) < threshold and np.ptp(progress) < .01
        if part[0,12] < .22 and motion > .05 and retreat > .035 and stalled:
            return dict(rule="iter_fixture_stalled_retreat_v1",task=task,
                        window=window,history=part.tolist(),contexts=ctx)
    return None


def recovery_plan(o, context):
    from oracle import PLANS, grasp_top, basket_drop, vertical, size_of, vertical_retreat
    side = context["side"]
    p,r = o.env.tcp(side)
    o.desired = {s:o.env.tcp(s) for s in ("left","right")}
    yield from o.grip(side,False,.5,stage="repair_open")
    yield from o.move(side,p+np.array([0.,0.,.10]),r,speed=.10,stage="repair_clear")
    if o.task != "T10":
        yield from PLANS[o.task](o)
        return
    for hand,obj,dy in [("left","alphabet_soup",.035),("right","tomato_sauce",-.035)]:
        basket=o.env.object_center("basket")
        center=o.env.object_center(obj)
        if deposited(center,basket):
            continue  # Never remove a completed object from the basket.
        orient=vertical(o,hand,[1.,0.,0.])
        # Read current physical object position, never restore its authored pose.
        yield from o.grip(hand,False,.5,stage=obj+":repair_open")
        yield from grasp_top(o,hand,obj,orient,depth=.03,
                             lift_to=basket[3]+size_of(o,obj)[2]+.06,stage_prefix=obj+":")
        yield from basket_drop(o,hand,obj,basket,orient,dy=dy)
        yield from vertical_retreat(o,hand,orient)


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
        states, actions, targets, times, history, stages, contexts = [], [], [], [], [], [], []
        teacher, boundary, proof = None, None, None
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
            row, context = observe_target(env, history)
            history.append(row)
            contexts.append(context)
            if teacher is None:
                err = float(np.max(np.abs(state - source["states"][t])))
                replay_error = max(replay_error, err)
                if err > .05:
                    raise ValueError(f"Replay state diverged at {t}: {err}")
                if failure_evidence(history, contexts, m["task"]) is not None:
                    boundary = t
                    proof = failure_evidence(history, contexts, m["task"])
                    teacher = Oracle(env)
                    env.fk(env.get_q())  # Oracle initializes target_pose; give recovery the measured FK again.
                    teacher.plan = recovery_plan(teacher, context)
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
                            fixture_context=np.asarray([json.dumps(c,sort_keys=True) for c in contexts]),
                            controller=np.asarray([int(boundary is not None and i >= boundary) for i in range(len(actions))], dtype=np.uint8))
        ds.save_episode(parallel_encoding=False)
        ds.finalize()
        validate_saved_dataset(pending / "dataset", states, actions, R.IMAGE_SHAPES)
        out = {**m, "episode_id": f"iter-fixture-repair-v1-{m['task']}-{m['seed']}",
               "wall_seconds": time.monotonic()-started,
               "collector_kind": "iter_recap_fixture_repair_v1", "action_source": "scripted_recovery", "prefix_actions": boundary,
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
