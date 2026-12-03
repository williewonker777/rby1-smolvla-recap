"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling.

TASK-390 T7 recipe v2 (t7-repair-v2/make_collector.py lists every change): an added T7 trigger (bowl never raised
more than V2_MAX_RISE by action V2_T_MIN, never inside) with its plan t7_v2_plan(); v1 and T9 unchanged."""
V2_T_MIN, V2_MAX_RISE = 420, 0.10
RULE = {}  # which T7 rule fired; read by recovery_plan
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
            or not 4020 <= m["seed"] <= 4029 or m["task"] not in ("T7", "T9")
            or m.get("policy", {}).get("sha256") != "c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061"
            or m.get("termination") != "horizon" or m.get("executed_actions") != m.get("horizon")
            or root.name.endswith(".pending")):
        raise ValueError("Require completed failed training-only autonomous T1/T2/T3 parent")
    return m


def component_state(env):
    """Read exact pinned task component predicates; never advance success clock."""
    from vendor import original_predicates as original
    c,e = env.success.context, env.success.env
    inside = bool(original.OU.obj_inside_of(e, "akita_black_bowl", c.drawer).item())
    far = bool(original.OU.gripper_obj_far(e, "akita_black_bowl").item())
    opened = bool(c.drawer.is_open(e,[c.top_drawer_joint_name],th=.3).item())
    closed = bool(c.drawer.is_closed(e,[c.bottom_drawer_joint_name]).item())
    return dict(inside=inside,far=far,opened=opened,closed=closed)


def observe_target(env, history):
    link = "Drawer001" if env.task == "T7" else "Drawer003"
    center = env.handle_point(link)
    tcp = env.tcp("left")[0]
    ctx = component_state(env)
    ctx.update(object=link,side="left",progress=float(env.drawer_travel(link)),
               bowl=env.object_center("bowl")[:3].tolist())
    row=[float(env.grip_open["left"]),*tcp,*center,0.,0.,0.,1.,float(env.time),
         float(np.linalg.norm(tcp-center))]
    return row,ctx


def failure_evidence(history, contexts, task):
    h=np.asarray(history,dtype=float)
    if len(h)<13 or h.ndim!=2 or h.shape[1]!=13 or not np.isfinite(h).all():
        return None
    for window in range(12,min(50,len(h)-1)+1):
        part=h[-window-1:]; ctx=contexts[-window-1:]
        travel=np.asarray([c["progress"] for c in ctx])
        retreat=part[-1,12]-part[0,12]
        if task=="T7":
            bowl=np.asarray([c["bowl"] for c in contexts])
            eligible=(not any(c["inside"] or c["opened"] for c in contexts)
                      and np.max(np.linalg.norm(bowl-bowl[0],axis=1))<.015
                      and np.max(travel)<.035)
        elif task=="T9":
            eligible=all(c["inside"] and not c["closed"] for c in ctx)
        else:
            return None
        if (eligible and np.all(part[:,0]==0) and part[0,12]<.22
                and retreat>.035 and np.ptp(travel)<.01):
            RULE["fired"] = "v1"
            return dict(rule="iter_partial_component_stall_v1",task=task,
                        window=window,history=part.tolist(),contexts=ctx,
                        initial_bowl=contexts[0]["bowl"])
    if task == "T7" and len(h) - 1 >= V2_T_MIN:
        bowl = np.asarray([c["bowl"] for c in contexts], dtype=float)
        rise = float(bowl[:, 2].max() - bowl[0, 2])
        if rise <= V2_MAX_RISE and not any(c["inside"] for c in contexts):
            RULE["fired"] = "v2"
            return dict(rule="iter_t7_bowl_not_lifted_v2", task=task, t=len(h) - 1, max_rise=rise,
                        progress=float(contexts[-1]["progress"]), history=h[-50:].tolist(), contexts=contexts[-50:],
                        initial_bowl=contexts[0]["bowl"])
    return None


def t7_v2_plan(o):
    """Finish the drawer opening if needed, then the bowl part of oracle.plan_T7 unchanged."""
    from oracle import UP, T7_CLEAR, place_held, pull_drawer, size_of, tilt_frame
    side = "left"
    travel = float(o.env.drawer_travel("Drawer001"))
    if travel < 0.20:
        yield from pull_drawer(o, side, "Drawer001", pull=0.225 - travel, beta=40, gamma=60, stage_prefix="drawer:")
    p = o.desired[side][0]
    yield from o.move(side, np.r_[p[:2], 1.15], stage="drawer:up")
    _, R = tilt_frame(o, side, 30, -15, 0)
    rim = size_of(o, "bowl")[0] / 2 - 0.006
    bowl = o.env.object_center("bowl")
    g = np.array([bowl[0] - rim, bowl[1], bowl[3] - 0.02])
    yield from o.move(side, np.r_[g[:2], 1.15], R, stage="bowl:approach")
    yield from o.move(side, g + 0.06 * UP, R, stage="bowl:approach")
    yield from o.move(side, g, R, speed=0.06, tol=0.005, settle=1.5, stage="bowl:pregrasp")
    yield from o.grip(side, True, 1.2, stage="bowl:grasp")
    yield from o.move(side, np.r_[g[:2], 1.15], R, speed=0.08, stage="bowl:lift")
    r = size_of(o, "bowl")[0] / 2
    x = o.env.handle_point("Drawer001")[0] + o.env.drawer_travel("Drawer001") + 0.045 - r - 0.007
    inside = o.env.drawer_inside("Drawer001")
    rest = np.array([x, inside[1], inside[2] + (bowl[3] - bowl[2])])
    yield from place_held(o, side, "bowl", rest, R, clearance=0.13, place_dz=0.015, stage_prefix="bowl:")
    yield from o.move(side, T7_CLEAR, stage="retreat")


def recovery_plan(o, context):
    from oracle import PLANS, UP, ready_R, tilt_frame
    side="left"
    p,r=o.env.tcp(side)
    o.desired={s:o.env.tcp(s) for s in ("left","right")}
    if o.task=="T7" and RULE.get("fired")=="v2":
        yield from o.grip(side,False,.5,stage="repair_open")
        yield from o.move(side,p+np.array([0.,0.,.10]),r,stage="repair_clear")
        yield from t7_v2_plan(o)
        return
    if o.task=="T7":
        # Only the certified closed-drawer/no-object-movement subcase is accepted.
        yield from o.grip(side,False,.5,stage="repair_open")
        yield from o.move(side,p+np.array([0.,0.,.10]),r,stage="repair_clear")
        yield from PLANS["T7"](o)
        return
    # T9: bowl is already inside by the original predicate; do not re-pick it.
    # push the open bottom drawer shut in two stages: (1) READY hand, closed fingertips on the handle
    # bar, until ~6 cm remain; (2) the READY hand would then hit the cabinet face above the drawer,
    # so finish with the fingertips pointing forward (70 deg tilt, 45 deg inward; offline search
    # >= 0.39 rad joint margin) so the palm stays behind the tips
    yield from o.grip(side, True, 0.5, stage="drawer:close_fingers")
    R = ready_R(o, side)
    a = -R[:, 2]
    h = o.env.handle_point("Drawer003")
    bar = h[0] - 0.006  # front of the handle bar
    tip = lambda x: np.array([x, h[1] + 0.03, 0.777]) - 0.031 * a
    yield from o.move(side, tip(bar - 0.04) + 0.08 * UP, R, stage="drawer:approach")
    yield from o.move(side, tip(bar - 0.04), R, speed=0.06, stage="drawer:prepush")
    closed = bar + o.env.drawer_travel("Drawer003")
    yield from o.move(side, tip(closed - 0.06), R, speed=0.06, settle=0.5, stage="drawer:push")
    p = o.desired[side][0]
    yield from o.move(side, p + np.array([-0.04, 0.0, 0.0]), R, speed=0.06, stage="drawer:regrip_pose")
    yield from o.move(side, p + np.array([-0.04, 0.0, 0.05]), R, speed=0.08, stage="drawer:regrip_pose")
    a2, R2 = tilt_frame(o, side, 70, 45, 0)
    h = o.env.handle_point("Drawer003")
    bar = h[0] - 0.006
    tip2 = lambda x: np.array([x, h[1], 0.777]) - 0.031 * a2
    yield from o.move(side, tip2(bar - 0.03) + 0.04 * UP, R2, stage="drawer:regrip_pose")
    yield from o.move(side, tip2(bar - 0.03), R2, speed=0.06, stage="drawer:prepush")
    closed_bar = bar + o.env.drawer_travel("Drawer003")
    yield from o.move(side, tip2(closed_bar + 0.012), R2, speed=0.05, settle=1.5, stage="drawer:push")
    yield from o.move(side, tip2(closed_bar - 0.07) + 0.06 * UP, R2, speed=0.08, stage="drawer:back")
    yield from o.move(side, tip2(closed_bar - 0.07) + 0.16 * UP, R2, speed=0.08, stage="drawer:back")
    # leave the cabinet front before turning the wrist back to READY (turning there drags the drawer)
    yield from o.move(side, np.array([0.38, 0.30, 0.98]), R2, speed=0.10, stage="retreat")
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
        out = {**m, "episode_id": f"iter-partial-repair-v2-{m['task']}-{m['seed']}",
               "wall_seconds": time.monotonic()-started,
               "collector_kind": "iter_recap_partial_repair_v2", "action_source": "scripted_recovery", "prefix_actions": boundary,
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
