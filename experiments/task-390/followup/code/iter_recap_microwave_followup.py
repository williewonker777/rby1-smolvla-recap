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
            or not 4020 <= m["seed"] <= 4029 or m["task"] != "T5"
            or m.get("policy", {}).get("sha256") != "c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061"
            or m.get("termination") != "horizon" or m.get("executed_actions") != m.get("horizon")
            or root.name.endswith(".pending")):
        raise ValueError("Require completed failed R1 TRAIN T5 parent")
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
    h=np.asarray(history,dtype=float)
    if task!="T5" or h.ndim!=2 or h.shape[1]!=13 or len(h)<32 or len(h)>412:
        return None
    if len(contexts)!=len(h) or not np.isfinite(h).all():
        return None
    pr=np.array([c["progress"] for c in contexts])
    if not np.isfinite(pr).all() or any(c["side"]!="right" for c in contexts):
        return None
    contact=np.flatnonzero((h[:,0]==0)&(h[:,12]<.06))
    if not len(contact):
        return None
    released=np.any((h[contact[0]+1:,0]==1)&(h[contact[0]+1:,12]>.10))
    if (released and np.all((pr[-24:]>.35)&(pr[-24:]<.92))
            and np.ptp(pr[-24:])<.004 and h[-1,12]>.20
            and h[-1,12]-h[-24,12]>.025):
        return dict(rule="iter_microwave_partial_plateau_v1",task=task,window=24,
                    history=h[-24:].tolist(),contexts=contexts[-24:],
                    first_contact=int(contact[0]),prior_release=True)
    return None


def closed_plane(points, hinge, theta):
    """Undo actual negative-z opening rotation; retain original plan's plane."""
    def rot_z(a):
        c,s=np.cos(a),np.sin(a)
        return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    points=np.asarray(points,float); hinge=np.asarray(hinge,float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<8
            or not np.isfinite(points).all() or not .35<theta<.92):
        raise ValueError("Unsupported live partial-door geometry")
    closed=(points-hinge)@rot_z(theta).T+hinge
    lo,hi=closed.min(0),closed.max(0)
    edge=np.array([hi[0]-.005,lo[1]])
    u=edge-hinge[:2]; length=np.linalg.norm(u)
    if not .08<length<.65:
        raise ValueError("Invalid hinge/free-edge radius")
    u=u/length; normal=np.array([-u[1],u[0]])
    if normal[0]<0:normal=-normal
    def post(angle, offset):
        return np.r_[hinge[:2]+rot_z(-angle)[:2,:2]@((length-.03)*u+offset*normal),hi[2]-.006]
    return post, dict(closed_min=lo.tolist(),closed_max=hi.tolist(),
                      hinge=hinge.tolist(),angle=theta,radius=float(length-.03))


def recovery_plan(o, context):
    import pinocchio as pin
    from oracle import UP, vertical, door_angle
    side="right"; o.desired={s:o.env.tcp(s) for s in ("left","right")}
    o.notes["partial_push"]={}
    def stop(reason):
        o.notes["partial_push"]["stop"]=reason
        o.desired[side]=o.env.tcp(side);o.stage="partial_push_rejected:"+reason
        while True:yield
    theta=door_angle(o)
    try:
        post,geometry=closed_plane(o.env._link_points_robot("Microwave089_door"),
                                   o.env.joint_anchor("microjoint"),theta)
    except ValueError:
        yield from stop("geometry")
        return
    o.notes["partial_push"]["geometry"]=geometry
    R=vertical(o,side,[0.,1.,0.])
    p,r=o.env.tcp(side)
    # Clear vertically before moving behind the free edge; never re-pull handle.
    yield from o.grip(side,False,.3,stage="partial_push_open")
    yield from o.move(side,np.r_[p[:2],max(p[2],post(theta,.026)[2]+.14)],
                      r,speed=.08,stage="partial_push_clear")
    yield from o.grip(side,True,.5,stage="partial_push_close")
    goal=post(theta,.026)+.12*UP
    yield from o.move(side,goal,R,speed=.07,stage="partial_push_approach")
    def reached(point):
        actual,rot=o.env.tcp(side)
        return np.linalg.norm(actual-point)<.012 and np.linalg.norm(pin.log3(R@rot.T))<.10
    if not reached(goal):
        yield from stop("approach_error")
        return
    insert=post(door_angle(o),.026)
    yield from o.move(side,insert,R,speed=.04,tol=.006,stage="partial_push_insert")
    if not reached(insert):
        yield from stop("insert_error")
        return
    start=door_angle(o)
    for angle in np.linspace(start,np.radians(80),7)[1:]:
        before=door_angle(o);point=post(angle,.016)
        yield from o.move(side,point,R,speed=.06,settle=.3,stage="partial_push_contact")
        after=door_angle(o)
        if after<before-.015 or after-before<.005:
            # Withdraw upward instead of continuing to shove a jammed door.
            yield from o.move(side,o.env.tcp(side)[0]+.10*UP,R,speed=.06,
                              stage="partial_push_no_progress_withdraw")
            yield from stop("no_progress")
            return
        if after>=.97:break
    yield from o.move(side,o.env.tcp(side)[0]+.10*UP,R,speed=.06,stage="partial_push_clear_final")
    yield from o.home(side)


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
               "collector_kind": "iter_recap_microwave_partial_push_v1", "action_source": "scripted_recovery", "prefix_actions": boundary,
               "success_original": success, "executed_actions": len(actions),
               "terminal_observation_index": len(actions), "official_steps": len(actions) + int(success),
               "actor_frame_indices": [0, len(actions)], "train_eligible": success and boundary is not None,
               "termination": "success_original" if success else "horizon",
               "parent": str(a.parent.resolve()), "parent_manifest_sha256": sha256(a.parent / "manifest.json"),
               "parent_execution_sha256": sha256(a.parent / "execution.npz"),
               "failure_proof": proof, "max_replay_state_error": replay_error,
               "collector_sha256": sha256(__file__),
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
