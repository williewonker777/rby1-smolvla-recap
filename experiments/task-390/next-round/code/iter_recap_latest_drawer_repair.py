"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling."""
import argparse
import json
from pathlib import Path
import traceback
import time

import numpy as np
from collect_recap_rollouts import sha256, validate_saved_dataset, validate_observation


import iter_recap_fixture_repair as fixture_helper
import iter_recap_latest_drawer_witness as latest_witness
from iter_recap_fixture_repair import observe_target as original_observe_target


WITNESS_SHA = "c6937a3f92624295eb89a725c61fc47a4f1fafc9c4fc66bb1a61790504d29866"


def witness_path(root):
    return Path(root).resolve().parents[4] / "train-diagnostics/latest-r3-drawer-4030.json"


def validate_parent(root):
    m, _, _ = latest_witness.validate_source(root)
    witness = witness_path(root)
    if sha256(witness) != WITNESS_SHA:
        raise ValueError("Exact R3 diagnostic witness hash mismatch")
    return m


def observe_target(env, history):
    row, context = original_observe_target(env, history)
    c = env.success.context
    context["official_open"] = bool(c.drawer.is_open(
        env.success.env, [c.top_joint_name], th=.5).item())
    return row, context


def failure_evidence(history, contexts, task):
    """Released partial pull, then measured stalled travel and empty retreat."""
    h = np.asarray(history, dtype=float)
    if (task != "T4" or h.ndim != 2 or h.shape[1] != 13 or len(h) < 31
            or len(h) != 181 or len(contexts) != len(h) or not np.isfinite(h).all()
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
    return {"rule": "latest_r3_drawer_partial_stall_v1", "task": task,
            "attempt_start": start, "progress": float(progress[-1]),
            "window": 20, "history": recent.tolist(), "contexts": contexts[-21:],
            "remaining_actions": 516 - (len(h)-1)}


def geometry_pregrasp_gate(ep, er, travel, baseline):
    return bool(np.isfinite([ep, er, travel, baseline]).all()
                and 0 <= ep <= .005 and 0 <= er <= .05 and travel >= baseline-.002)


def contact_veto(contacts, allow_fingers=False):
    return any(c["drawer001"] and (not allow_fingers or not c["finger"])
               for c in contacts)


def recovery_plan(o, context):
    """One preregisterable geometry candidate, with live measured contact guards."""
    import pinocchio as pin
    from oracle import bar_grasp_frame, UP
    from iter_recap_contact_witness import contact_rows
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    side = "left"
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    initial = o.env.drawer_travel("Drawer001")
    raw = []
    def callback(headers, data):
        raw.extend(contact_rows(headers, data, PhysicsSchemaTools.intToSdfPath))
    o._geometry_contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
    o.notes["geometry_candidate"] = {"beta": 40, "gamma": 40, "xshift": -.020,
                                      "yshift": -.010, "zshift": .010}
    safe = o.env.tcp(side)

    def guarded(generator, allow_fingers=False, check_regression=True):
        nonlocal safe
        for value in generator:
            previous = o.env.tcp(side)
            raw.clear()
            yield value
            travel = o.env.drawer_travel("Drawer001")
            veto = contact_veto(raw, allow_fingers)
            regressed = check_regression and travel < initial-.002
            if veto or regressed:
                o.notes["geometry_abort"] = {"contact_veto": veto, "progress_regressed": regressed,
                    "travel": travel, "contacts": list(raw), "time": float(o.env.time)}
                # Return only to the immediately preceding measured safe configuration.
                # Never continue insertion/closing after the guard; no fixture reset.
                o.env.grip_open[side] = True
                yield from o.move(side, safe[0], safe[1], speed=.04, settle=.3,
                                  stage="geometry_abort_reverse")
                o.desired[side] = o.env.tcp(side)
                o.stage = "geometry_abort_hold"
                while True:
                    yield
            safe = previous

    yield from o.grip(side, False, .3, stage="geometry_open")
    approach, rotation = bar_grasp_frame(o, side, np.radians(40), np.radians(40))
    handle = o.env.handle_point("Drawer001")
    # Restrict to the calibrated TRAIN4030 live neighborhood, not general deployment.
    if abs(initial-.10433662682771683) > .002 or np.linalg.norm(handle-[.6380600593903205, .000005520803205219527, .9873657938026101]) > .002:
        o.notes["geometry_abort"] = {"reason": "outside_calibrated_neighborhood"}
        while True:
            o.stage = "geometry_not_applicable"
            yield
    grasp = handle + [-.020, -.010, .010]
    yield from guarded(o.move(side, grasp-.10*approach+.02*UP, rotation,
                               stage="geometry_approach"))
    yield from guarded(o.move(side, grasp, rotation, speed=.05, tol=.005,
                               settle=1.5, stage="geometry_pregrasp"))
    pos, rot = o.env.tcp(side)
    ep = float(np.linalg.norm(pos-grasp))
    er = float(np.linalg.norm(pin.log3(rotation @ rot.T)))
    o.notes["pregrasp"] = {"position_error": ep, "rotation_error": er}
    if not geometry_pregrasp_gate(ep, er, o.env.drawer_travel("Drawer001"), initial):
        o.notes["geometry_abort"] = {"reason": "measured_pregrasp"}
        o.desired[side] = o.env.tcp(side)
        while True:
            o.stage = "geometry_pregrasp_rejected"
            yield
    yield from guarded(o.grip(side, True, 1., stage="geometry_grasp"), allow_fingers=True)
    for _ in range(4):
        c = o.env.success.context
        if bool(c.drawer.is_open(o.env.success.env, [c.top_joint_name], th=.5).item()):
            break
        before = o.env.drawer_travel("Drawer001")
        if before >= .15:
            break
        point = o.env.tcp(side)[0]-np.array([min(.025,.15-before),0,0])
        yield from guarded(o.move(side, point, rotation, speed=.06,
                                   stage="geometry_pull"), allow_fingers=True)
        after = o.env.drawer_travel("Drawer001")
        o.notes.setdefault("pull_witnesses", []).append({"before": before, "after": after})
        if after-before < .005:
            o.notes["geometry_abort"] = {"reason": "no_pull_progress"}
            break
    yield from o.grip(side, False, .8, stage="geometry_release")
    point = o.env.tcp(side)[0]
    yield from o.move(side, point+.06*UP, rotation, speed=.05, stage="geometry_release_up")
    yield from o.move(side, point+.06*UP-.06*np.r_[approach[:2],0.], rotation,
                      speed=.08, stage="geometry_release_back")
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
        if (sha256(sim_env.__file__) != m["sources_sha256"]["vla_lab/scripts/sim_env.py"]
                or sha256(R.__file__) != m["sources_sha256"]["scripts/rby1_format.py"]):
            raise ValueError("Frozen R3 runtime changed")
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
                if err > .005:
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
        out = {**m, "episode_id": f"iter-latest-drawer-repair-v1-{m['task']}-{m['seed']}",
               "wall_seconds": time.monotonic()-started,
               "collector_kind": "iter_recap_latest_drawer_repair_v1", "action_source": "scripted_recovery", "prefix_actions": boundary,
               "success_original": success, "executed_actions": len(actions),
               "terminal_observation_index": len(actions), "official_steps": len(actions) + int(success),
               "actor_frame_indices": [0, len(actions)], "train_eligible": success and boundary is not None,
               "termination": "success_original" if success else "horizon",
               "parent": str(a.parent.resolve()), "parent_manifest_sha256": sha256(a.parent / "manifest.json"),
               "parent_execution_sha256": sha256(a.parent / "execution.npz"),
               "failure_proof": proof, "max_replay_state_error": replay_error,
               "collector_sha256": sha256(__file__),
               "fixture_helper_sha256": sha256(fixture_helper.__file__),
               "source_validator_sha256": sha256(latest_witness.__file__),
               "diagnostic_witness_sha256": WITNESS_SHA,
               "source_policy_generation": "R3",
               "contact_helper_sha256": sha256(__import__("iter_recap_contact_witness").__file__),
               "recovery_witnesses": teacher.notes if teacher else {},
               "special_provenance": "Exact TRAIN4030 geometry-screened binary-close candidate; no eval access",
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
