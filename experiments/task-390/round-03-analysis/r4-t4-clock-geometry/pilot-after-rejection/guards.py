"""Exact TRAIN entry and conservative live safety checks; no physics imports."""
from pathlib import Path
import numpy as np

SEED, CUT, HORIZON = 4037, 200, 516
SCENE_BODY = "/World/Scene/storage_furniture_right_group_1/StorageFurniture136_Drawer001"
HANDLE = SCENE_BODY + "/Collisions/StorageFurniture136_Drawer001_Collider1_m"
FINGER_ACTORS = tuple("/World/Robot/left_gripper/ee_finger_l" + str(i) for i in (1, 2))
FINGER_COLLIDERS = tuple(p + "/collisions/finger_mesh" for p in FINGER_ACTORS)
FINGER_JOINTS = ("gripper_finger_l1", "gripper_finger_l2")
ALLOWED_GEOMETRY = {(f"ee_finger_l{i}/collisions/finger_mesh", Path(HANDLE).name) for i in (1, 2)}


def measured_fingers(env):
    """TaskEnv.get_q is the pinned articulation feedback, not env.target."""
    names = list(env.names)
    q = np.asarray(env.get_q(), dtype=float)
    if len(names) != len(set(names)) or q.shape != (18,) or not np.isfinite(q).all():
        raise ValueError("invalid measured articulation state")
    ids = [names.index(j) for j in FINGER_JOINTS]
    if list(env.fingers["left"]) != ids:
        raise ValueError("left finger body/joint mapping mismatch")
    return {j: float(q[i]) for j, i in zip(FINGER_JOINTS, ids, strict=True)}


def aperture_ok(measured):
    if not isinstance(measured, dict) or set(measured) != set(FINGER_JOINTS):
        return False
    values = [measured[j] for j in FINGER_JOINTS]
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.floating)) for x in values):
        return False
    return bool(np.isfinite(values).all() and .040 <= -values[0] <= .045 and .040 <= values[1] <= .045)


def contact_rows(headers, data, decode):
    """Retain exact actor AND collider identity from the pinned PhysX headers.

    Unknown/nonfinite fields are an error, not absent contacts. The caller must
    latch a hold on callback errors; native callback exceptions are insufficient.
    """
    out = []
    for header in headers:
        a, b = str(decode(header.actor0)), str(decode(header.actor1))
        if not (a.startswith("/World/Robot/") or b.startswith("/World/Robot/")):
            continue
        c, d = str(decode(header.collider0)), str(decode(header.collider1))
        if not all(p.startswith("/") for p in (a, b, c, d)):
            raise ValueError("unresolved contact body/collider")
        start, count = header.contact_data_offset, header.num_contact_data
        if type(start) is not int or type(count) is not int or start < 0 or count < 0 or start + count > len(data):
            raise ValueError("invalid contact data range")
        impulses = []
        for i in range(start, start+count):
            vector = np.asarray(data[i].impulse, dtype=float)
            if vector.shape != (3,):
                raise ValueError("invalid contact impulse vector")
            impulses.append(float(np.linalg.norm(vector)))
        if not np.isfinite(impulses).all():
            raise ValueError("nonfinite contact impulse")
        if not impulses or max(impulses) == 0:
            continue
        if not a.startswith("/World/Robot/"):
            a, b, c, d = b, a, d, c
        out.append(dict(robot=a, scene=b, robot_collider=c, scene_collider=d,
                        max_impulse=max(impulses), contact_count=count))
    return out


def contact_veto(rows, allow_handle=False):
    """Any nonzero robot contact is a veto except qualified finger/handle grasp.

    This is an impulse/contact veto, not an invented calibrated maximum gripping
    force. Finger vs front panel, right hand, palm, unknown, and robot self-contact
    are all rejected, even when the rigid scene body is Drawer001.
    """
    for row in rows:
        if not np.isfinite(row["max_impulse"]) or row["max_impulse"] <= 0:
            return True
        pair = row["robot"], row["robot_collider"]
        if not (allow_handle and pair in set(zip(FINGER_ACTORS, FINGER_COLLIDERS, strict=True))
                and row["scene"] == SCENE_BODY and row["scene_collider"] == HANDLE):
            return True
    return False


def geometry_veto(hits, allow_handle=False):
    return any(not allow_handle or tuple(pair) not in ALLOWED_GEOMETRY for pair in hits)


def safety_reason(*, initial, travel, measured, contacts, hits, allow_handle, callback_error=None):
    if callback_error:
        return "contact_callback_unverified"
    if not np.isfinite([initial, travel]).all() or travel < initial - .002:
        return "drawer_progress_regressed"
    if not allow_handle and not aperture_ok(measured):
        return "measured_fingers_outside_40_45mm"
    if contact_veto(contacts, allow_handle):
        return "unexpected_nonzero_contact"
    if geometry_veto(hits, allow_handle):
        return "modeled_clearance_veto"
    return None


def open_hold(o, reason):
    """No reversing to a proxy pose: hold actual joint feedback and command open."""
    o.notes["pilot_abort"] = {"reason": reason, "time": float(o.env.time)}
    o._pilot_abort = reason
    while True:
        q = np.asarray(o.env.get_q(), dtype=float)
        for side in ("left", "right"):
            o.joint_goal[side] = q[o.env.arms[side]].copy()
            o.active[side] = True
        o.env.grip_open["left"] = True
        o.stage = "r4_t4_4037_open_hold:" + reason
        yield


def recovery_plan(o, context):
    """Distinct 4037-only plan; the old 4030 calibrated controller is never called."""
    import pinocchio as pin
    from oracle import bar_grasp_frame, UP

    runtime = o.env._r4_t4_pilot
    runtime.teacher = o
    if not runtime.admitted or o.task != "T4" or o.env.seed != SEED:
        yield from open_hold(o, "not_exact_admitted_4037")
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    initial = runtime.initial
    approach, rotation = bar_grasp_frame(o, "left", np.radians(40), np.radians(40))
    grasp = o.env.handle_point("Drawer001") + [-.020, -.010, .010]
    o.notes["pilot_identity"] = {"task": "T4", "seed": SEED, "cut": CUT,
        "pose_degrees": [40, 40], "handle_offset_m": [-.020, -.010, .010],
        "historical_4030_calibration_not_used_or_relaxed": True}

    def guarded(generator, allow_handle=False):
        runtime.allow_handle = allow_handle
        while True:
            reason = runtime.check_current(allow_handle)
            if reason:
                yield from open_hold(o, reason)
            try:
                value = next(generator)
            except StopIteration:
                return
            yield value

    yield from guarded(o.grip("left", False, .3, stage="r4_t4_open"))
    yield from guarded(o.move("left", grasp - .10*approach + .02*UP, rotation, stage="r4_t4_approach"))
    yield from guarded(o.move("left", grasp, rotation, speed=.05, tol=.005, settle=1.5,
                              stage="r4_t4_pregrasp"))
    p, rot = o.env.tcp("left")
    ep, er = float(np.linalg.norm(p-grasp)), float(np.linalg.norm(pin.log3(rotation @ rot.T)))
    o.notes["pregrasp"] = {"position_error": ep, "rotation_error": er}
    if not (np.isfinite([ep, er]).all() and ep <= .005 and er <= .05
            and o.env.drawer_travel("Drawer001") >= initial-.002):
        yield from open_hold(o, "measured_pregrasp")
    yield from guarded(o.grip("left", True, 1., stage="r4_t4_grasp"), True)
    for _ in range(4):
        c = o.env.success.context
        if bool(c.drawer.is_open(o.env.success.env, [c.top_joint_name], th=.5).item()):
            break
        before = o.env.drawer_travel("Drawer001")
        if before >= .15:
            break
        point = o.env.tcp("left")[0] - np.array([min(.025, .15-before), 0., 0.])
        yield from guarded(o.move("left", point, rotation, speed=.06, stage="r4_t4_pull"), True)
        after = o.env.drawer_travel("Drawer001")
        o.notes.setdefault("pull_witnesses", []).append({"before": before, "after": after})
        if after-before < .005:
            yield from open_hold(o, "no_measured_pull_progress")
    # During release, permit only the same exact finger/handle pair while opening.
    yield from guarded(o.grip("left", False, .8, stage="r4_t4_release"), True)
    point = o.env.tcp("left")[0]
    yield from guarded(o.move("left", point+.06*UP, rotation, speed=.05, stage="r4_t4_release_up"))
    yield from guarded(o.move("left", point+.06*UP-.06*np.r_[approach[:2], 0.], rotation,
                              speed=.08, stage="r4_t4_release_back"))
    yield from guarded(o.home("left"))
    # Preserve the contact/clearance guard during the original success latch.
    while True:
        reason = runtime.check_current(False)
        if reason:
            yield from open_hold(o, reason)
        o.stage = "r4_t4_guarded_success_latch"
        yield
