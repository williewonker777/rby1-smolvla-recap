"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling.

TASK-390 T4 recipe v2 (t4-repair/make_collector.py lists every change): the trigger is the policy's own early
release of the handle (t4_release_short_v2) and the plan continues the pull without re-grasping. The frozen v1
trigger and plan are kept under _frozen_v1_* names and are not called."""
T4_CLOSED_STEPS, T4_NEAR, T4_MIN_TRAVEL, T4_MAX_TRAVEL, T4_TARGET = 12, .06, .03, .14, .17
import argparse
import json
from pathlib import Path
import traceback
import time

import numpy as np
from collect_recap_rollouts import sha256, validate_saved_dataset, validate_observation


import iter_recap_fixture_repair as fixture_helper
from iter_recap_fixture_repair import validate_parent as original_validate_parent
from iter_recap_fixture_repair import observe_target as original_observe_target


def validate_parent(root):
    m = original_validate_parent(root)
    if m["task"] != "T4" or m["seed"] not in (4025, 4026, 4027):
        raise ValueError("Require failed TRAIN T4 seed 4025..4027")
    return m


def observe_target(env, history):
    row, context = original_observe_target(env, history)
    c = env.success.context
    context["official_open"] = bool(c.drawer.is_open(
        env.success.env, [c.top_joint_name], th=.5).item())
    return row, context


def failure_evidence(history, contexts, task):
    """T4 v2: the policy has just released the handle bar with the drawer short of the target opening."""
    h = np.asarray(history, dtype=float)
    if (task != "T4" or h.ndim != 2 or h.shape[1] != 13 or len(h) < T4_CLOSED_STEPS + 1
            or len(contexts) != len(h) or not np.isfinite(h).all()):
        return None
    travel = float(contexts[-1]["progress"])
    if (h[-1, 0] == 1 and np.all(h[-T4_CLOSED_STEPS - 1:-1, 0] == 0) and h[-1, 12] < T4_NEAR
            and T4_MIN_TRAVEL <= travel < T4_MAX_TRAVEL):
        return {"rule": "t4_release_short_v2", "task": task, "t": len(h) - 1, "travel": travel,
                "distance": float(h[-1, 12]), "history": h[-T4_CLOSED_STEPS - 1:].tolist(),
                "contexts": contexts[-T4_CLOSED_STEPS - 1:], "remaining_actions": 516 - (len(h) - 1)}
    return None


def recovery_plan(o, context):
    """T4 v2: close on the same bar again, pull straight back to T4_TARGET, release, rise, back off, home."""
    from oracle import UP
    side = "left"
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    p, R = o.env.tcp(side)
    travel = float(o.env.drawer_travel("Drawer001"))
    pull = float(np.clip(T4_TARGET - travel, .03, .10))
    o.notes["t4_v2"] = {"travel_at_takeover": travel, "pull": pull}
    yield from o.grip(side, True, .5, stage="t4v2:regrip")
    yield from o.move(side, p - np.array([pull, 0., 0.]), R, speed=.06, stage="t4v2:pull")
    o.notes["t4_v2"]["travel_after_pull"] = float(o.env.drawer_travel("Drawer001"))
    yield from o.grip(side, False, .8, stage="t4v2:release")
    q = o.desired[side][0]
    yield from o.move(side, q + .06 * UP, R, speed=.05, stage="t4v2:release_up")
    yield from o.move(side, q + .06 * UP - np.array([.06, 0., 0.]), R, speed=.08, stage="t4v2:release_back")
    yield from o.home(side)


def _frozen_v1_failure_evidence(history, contexts, task):
    """Released partial pull, then measured stalled travel and empty retreat."""
    h = np.asarray(history, dtype=float)
    if (task != "T4" or h.ndim != 2 or h.shape[1] != 13 or len(h) < 31
            or len(contexts) != len(h) or not np.isfinite(h).all()
            or 516 - (len(h) - 1) < 240):
        return None
    progress = np.asarray([c["progress"] for c in contexts])
    recent = h[-21:]
    if (not np.isfinite(progress).all() or contexts[-1].get("official_open", False)
            or not .025 < progress[-1] < .11
            or np.ptp(progress[-21:]) > .003
            or not np.all(recent[:, 0] == 1) or recent[-1, 12] < .12):
        return None
    contacts = np.flatnonzero((h[:, 0] == 0) & (h[:, 12] < .06))
    if len(contacts) == 0:
        return None
    start = int(contacts[0])
    if progress[-1] - progress[start] < .02 or recent[-1, 12] - h[start, 12] < .08:
        return None
    return {"rule": "drawer_partial_released_stall_v1", "task": task,
            "attempt_start": start, "progress": float(progress[-1]),
            "window": 20, "history": recent.tolist(), "contexts": contexts[-21:],
            "remaining_actions": 516 - (len(h)-1)}


def _frozen_v1_recovery_plan(o, context):
    """Regrasp live handle and pull only the missing travel, never close/reset drawer."""
    import pinocchio as pin
    from oracle import bar_grasp_frame, UP
    side = "left"
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}

    def stop(reason):
        o.notes["drawer_stop"] = reason
        o.desired[side] = o.env.tcp(side)
        o.stage = "drawer_rejected:" + reason
        while True:
            yield

    initial = o.env.drawer_travel("Drawer001")
    yield from o.grip(side, False, .3, stage="drawer_followup_open")
    approach, rotation = bar_grasp_frame(o, side, np.radians(60), np.radians(40))
    grasp = o.env.handle_point("Drawer001") + np.array([-.008, -.01, 0.])
    yield from o.move(side, grasp - .10*approach + .02*UP, rotation,
                      stage="drawer_followup_approach")
    yield from o.move(side, grasp, rotation, speed=.05, tol=.005,
                      settle=1., stage="drawer_followup_pregrasp")
    pos, rot = o.env.tcp(side)
    ep = float(np.linalg.norm(pos-grasp))
    er = float(np.linalg.norm(pin.log3(rotation @ rot.T)))
    o.notes["pregrasp"] = {"position_error": ep, "rotation_error": er}
    if ep > .008 or er > .08:
        yield from stop("pregrasp")
    if o.env.drawer_travel("Drawer001") < initial-.005:
        yield from stop("progress_regressed")
    yield from o.grip(side, True, 1., stage="drawer_followup_grasp")
    # Incremental live feedback retains attained travel and stops pulling once opened.
    for _ in range(6):
        c = o.env.success.context
        if bool(c.drawer.is_open(o.env.success.env, [c.top_joint_name], th=.5).item()):
            break
        before = o.env.drawer_travel("Drawer001")
        if before >= .15:
            break
        point = o.env.tcp(side)[0] - np.array([min(.025, .15-before), 0, 0])
        yield from o.move(side, point, rotation, speed=.06, stage="drawer_followup_pull")
        after = o.env.drawer_travel("Drawer001")
        o.notes.setdefault("pull_witnesses", []).append({"before": before, "after": after})
        if after-before < .005:
            yield from stop("pull_did_not_move_drawer")
    yield from o.grip(side, False, .8, stage="drawer_followup_release")
    point = o.env.tcp(side)[0]
    yield from o.move(side, point+.06*UP, rotation, speed=.05,
                      stage="drawer_followup_release_up")
    yield from o.move(side, point+.06*UP-.06*np.r_[approach[:2], 0.], rotation,
                      speed=.08, stage="drawer_followup_release_back")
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
        out = {**m, "episode_id": f"iter-t4-release-repair-v2-{m['task']}-{m['seed']}",
               "wall_seconds": time.monotonic()-started,
               "collector_kind": "iter_recap_t4_release_repair_v2", "action_source": "scripted_recovery", "prefix_actions": boundary,
               "success_original": success, "executed_actions": len(actions),
               "terminal_observation_index": len(actions), "official_steps": len(actions) + int(success),
               "actor_frame_indices": [0, len(actions)], "train_eligible": success and boundary is not None,
               "termination": "success_original" if success else "horizon",
               "parent": str(a.parent.resolve()), "parent_manifest_sha256": sha256(a.parent / "manifest.json"),
               "parent_execution_sha256": sha256(a.parent / "execution.npz"),
               "failure_proof": proof, "max_replay_state_error": replay_error,
               "collector_sha256": sha256(__file__),
               "fixture_helper_sha256": sha256(fixture_helper.__file__),
               "recovery_witnesses": teacher.notes if teacher else {},
               "special_provenance": "TRAIN-only partial-drawer followup after round01; no eval access",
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
