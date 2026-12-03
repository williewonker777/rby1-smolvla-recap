"""T7 correction recipe v2 (TASK-390, Claude, 2026-12-02): render repair_t7_v2.py from the frozen component collector.

Why: the frozen T7 trigger (iter_partial_component_stall_v1: closed drawer, unmoved bowl, a stalled pull) never fired on a
failure of the Round06 B0 repeats (0/18) or of the Round09 VLM T7 specialist (Round11, 0/21), so T7 has had no new
corrections since Round04. On the Round11 TRAIN failures (fixture contexts of the no-takeover children) 16 of 21 never
raised the bowl more than 2.5 cm; the five that lifted it did so at actions 353-380.
v2 adds one T7 trigger after v1's: at action t >= 420 (the latest TRAIN lift 380 + 40), the bowl has never risen more than
10 cm above its start and was never inside. The v2 plan: open the hand and rise 10 cm (as v1), pull the top drawer to the
oracle's full opening if it is open less than 0.20 m (pull_drawer by 0.225 - travel), then the bowl part of oracle.plan_T7
unchanged (rim pinch, lift, place in the drawer front, T7_CLEAR). v1 and its plan stay as they are; T9 is unchanged.
The paper's corrections are expert interventions when the policy is failing; this widens when the scripted expert steps in,
not how a correction is verified (success_original after takeover, no reset, replay checks, as before).
Usage: make_collector.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "code/repair_round01_partial.py"
SRC_SHA = "6c8d80b6ebde879915c9b6ff686aa7ab0c04790a4189aaf23c00910fa00fc279"
OUT = HERE / "repair_t7_v2.py"
EDITS = [
    ('"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling."""\n',
     '"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling.\n\n'
     'TASK-390 T7 recipe v2 (t7-repair-v2/make_collector.py lists every change): an added T7 trigger (bowl never raised\n'
     'more than V2_MAX_RISE by action V2_T_MIN, never inside) with its plan t7_v2_plan(); v1 and T9 unchanged."""\n'
     'V2_T_MIN, V2_MAX_RISE = 420, 0.10\nRULE = {}  # which T7 rule fired; read by recovery_plan\n'),
    ('            return dict(rule="iter_partial_component_stall_v1",task=task,\n',
     '            RULE["fired"] = "v1"\n            return dict(rule="iter_partial_component_stall_v1",task=task,\n'),
    ('                        initial_bowl=contexts[0]["bowl"])\n    return None\n',
     '                        initial_bowl=contexts[0]["bowl"])\n'
     '    if task == "T7" and len(h) - 1 >= V2_T_MIN:\n'
     '        bowl = np.asarray([c["bowl"] for c in contexts], dtype=float)\n'
     '        rise = float(bowl[:, 2].max() - bowl[0, 2])\n'
     '        if rise <= V2_MAX_RISE and not any(c["inside"] for c in contexts):\n'
     '            RULE["fired"] = "v2"\n'
     '            return dict(rule="iter_t7_bowl_not_lifted_v2", task=task, t=len(h) - 1, max_rise=rise,\n'
     '                        progress=float(contexts[-1]["progress"]), history=h[-50:].tolist(), contexts=contexts[-50:],\n'
     '                        initial_bowl=contexts[0]["bowl"])\n'
     '    return None\n\n\n'
     'def t7_v2_plan(o):\n'
     '    """Finish the drawer opening if needed, then the bowl part of oracle.plan_T7 unchanged."""\n'
     '    from oracle import UP, T7_CLEAR, place_held, pull_drawer, size_of, tilt_frame\n'
     '    side = "left"\n'
     '    travel = float(o.env.drawer_travel("Drawer001"))\n'
     '    if travel < 0.20:\n'
     '        yield from pull_drawer(o, side, "Drawer001", pull=0.225 - travel, beta=40, gamma=60, stage_prefix="drawer:")\n'
     '    p = o.desired[side][0]\n'
     '    yield from o.move(side, np.r_[p[:2], 1.15], stage="drawer:up")\n'
     '    _, R = tilt_frame(o, side, 30, -15, 0)\n'
     '    rim = size_of(o, "bowl")[0] / 2 - 0.006\n'
     '    bowl = o.env.object_center("bowl")\n'
     '    g = np.array([bowl[0] - rim, bowl[1], bowl[3] - 0.02])\n'
     '    yield from o.move(side, np.r_[g[:2], 1.15], R, stage="bowl:approach")\n'
     '    yield from o.move(side, g + 0.06 * UP, R, stage="bowl:approach")\n'
     '    yield from o.move(side, g, R, speed=0.06, tol=0.005, settle=1.5, stage="bowl:pregrasp")\n'
     '    yield from o.grip(side, True, 1.2, stage="bowl:grasp")\n'
     '    yield from o.move(side, np.r_[g[:2], 1.15], R, speed=0.08, stage="bowl:lift")\n'
     '    r = size_of(o, "bowl")[0] / 2\n'
     '    x = o.env.handle_point("Drawer001")[0] + o.env.drawer_travel("Drawer001") + 0.045 - r - 0.007\n'
     '    inside = o.env.drawer_inside("Drawer001")\n'
     '    rest = np.array([x, inside[1], inside[2] + (bowl[3] - bowl[2])])\n'
     '    yield from place_held(o, side, "bowl", rest, R, clearance=0.13, place_dz=0.015, stage_prefix="bowl:")\n'
     '    yield from o.move(side, T7_CLEAR, stage="retreat")\n'),
    ('    if o.task=="T7":\n        # Only the certified closed-drawer/no-object-movement subcase is accepted.\n',
     '    if o.task=="T7" and RULE.get("fired")=="v2":\n'
     '        yield from o.grip(side,False,.5,stage="repair_open")\n'
     '        yield from o.move(side,p+np.array([0.,0.,.10]),r,stage="repair_clear")\n'
     '        yield from t7_v2_plan(o)\n'
     '        return\n'
     '    if o.task=="T7":\n        # Only the certified closed-drawer/no-object-movement subcase is accepted.\n'),
    ('"episode_id": f"iter-partial-repair-v1-{m[\'task\']}-{m[\'seed\']}"', '"episode_id": f"iter-partial-repair-v2-{m[\'task\']}-{m[\'seed\']}"'),
    ('"collector_kind": "iter_recap_partial_repair_v1"', '"collector_kind": "iter_recap_partial_repair_v2"'),
]


def render():
    text = SRC.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SRC_SHA:
        raise SystemExit("frozen component collector changed")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("repair_t7_v2.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("repair_t7_v2.py", hashlib.sha256(t.encode()).hexdigest())
