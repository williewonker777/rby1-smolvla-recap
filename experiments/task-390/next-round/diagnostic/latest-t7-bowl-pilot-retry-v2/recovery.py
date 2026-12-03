"""Measured guarded bowl-only suffix of pinned Oracle T7; no drawer operation."""
import numpy as np


def upright_cos(env):
    # Compare against initial scene upright, not an assumed USD local axis.
    from sim_env import quat_to_mat
    key = env.success_key("bowl")
    (_, q0), _, _ = env.success.initial_bodies[key][0]
    initial = env.rot_to_robot(quat_to_mat(q0))
    _, rotation = env.object_pose(key)
    return float((rotation @ initial.T @ np.array([0., 0., 1.]))[2])


def entry_ok(tcp, bowl, start_bowl, upright):
    return (np.isfinite(upright) and upright >= np.cos(np.deg2rad(5))
            and tcp[2] >= 1.13 and np.linalg.norm(bowl-start_bowl) <= .004)


def held_ok(tcp, bowl, start_bowl):
    return bowl[2]-start_bowl[2] >= .055 and np.linalg.norm(tcp-bowl) <= .13


def deposit_ok(inside, bowl, rest):
    return bool(inside and np.linalg.norm(bowl[:2]-rest[:2]) <= .025 and abs(bowl[2]-rest[2]) <= .025)


def recovery_plan(o, context, component_state):
    from oracle import UP, T7_CLEAR, tilt_frame, size_of, place_held
    side = "left"
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    start_tcp, rotation = o.desired[side]
    start_bowl = np.asarray(context["bowl"])
    start_drawer = context["progress"]

    def hold(reason):
        o.desired[side] = o.env.tcp(side)
        o.active[side] = True
        o.stage = "t7_bowl_guard_abort:" + reason
        while True:
            yield

    def drawer_ok():
        return component_state(o.env)["opened"] and abs(o.env.drawer_travel("Drawer001")-start_drawer) <= .006

    def guarded(plan, stationary=False):
        while True:
            if not drawer_ok():
                yield from hold("drawer_moved")
            if stationary and (np.linalg.norm(o.env.object_center("bowl")[:3]-start_bowl) > .004
                               or not np.isfinite(upright_cos(o.env)) or upright_cos(o.env) < np.cos(np.deg2rad(5))):
                yield from hold("bowl_moved_before_grasp")
            try:
                step = next(plan)
            except StopIteration:
                return
            yield step

    if not entry_ok(start_tcp, o.env.object_center("bowl")[:3], start_bowl, upright_cos(o.env)):
        yield from hold("entry")
    yield from guarded(o.grip(side, False, .4, stage="bowl:open"), stationary=True)
    yield from guarded(o.move(side, np.r_[start_tcp[:2], 1.15], rotation, speed=.075, stage="bowl:clear"), stationary=True)
    tcp = o.env.tcp(side)[0]
    if tcp[2] < 1.135 or np.linalg.norm(tcp[:2]-start_tcp[:2]) > .015:
        yield from hold("clearance")
    # Exact stock T7 latter-stage grasp and placement geometry, no pull_drawer.
    _, R = tilt_frame(o, side, 30, -15, 0)
    rim = size_of(o, "bowl")[0] / 2 - .006
    bowl = o.env.object_center("bowl")
    g = np.array([bowl[0]-rim, bowl[1], bowl[3]-.02])
    yield from guarded(o.move(side, np.r_[g[:2], 1.15], R, stage="bowl:approach"), stationary=True)
    yield from guarded(o.move(side, g+.06*UP, R, stage="bowl:approach"), stationary=True)
    yield from guarded(o.move(side, g, R, speed=.06, tol=.005, settle=1.5, stage="bowl:pregrasp"), stationary=True)
    yield from guarded(o.grip(side, True, 1.2, stage="bowl:grasp"))
    yield from guarded(o.move(side, np.r_[g[:2], 1.15], R, speed=.08, stage="bowl:lift"))
    if not held_ok(o.env.tcp(side)[0], o.env.object_center("bowl")[:3], start_bowl):
        yield from hold("empty_lift")
    r = size_of(o, "bowl")[0]/2
    x = o.env.handle_point("Drawer001")[0]+o.env.drawer_travel("Drawer001")+.045-r-.007
    inside = o.env.drawer_inside("Drawer001")
    rest = np.array([x, inside[1], inside[2]+(bowl[3]-bowl[2])])
    yield from guarded(place_held(o, side, "bowl", rest, R, clearance=.13, place_dz=.015, stage_prefix="bowl:"))
    if not deposit_ok(component_state(o.env)["inside"], o.env.object_center("bowl"), rest):
        yield from hold("no_deposit")
    yield from guarded(o.move(side, T7_CLEAR, stage="retreat"))
