"""T4 correction recipe v2 (TASK-390, Claude, delegated, 2026-12-02): render repair_t4_collector.py from the frozen T4
drawer collector (followup/code/iter_recap_drawer_followup.py, sha pinned).

Why: B0 fails T4 by releasing the handle too early. All 8 B0 failures on the confirmation seeds and the 1 on the
development seeds end with the drawer at 0.095-0.115 m, while success needs 0.5 x 0.2296 = 0.1148 m. The frozen recipe
takes over after the release and retreat and re-grasps the handle. Its four TRAIN attempts (4025, 4032, 4034, 4043) all
pushed the drawer back about 1.2 cm while approaching the pregrasp and stopped with "progress_regressed". v2 does not
re-grasp. It takes over at the release itself, where a human would step in: the left gripper has just been commanded
open after at least 12 closed steps, the TCP is within 6 cm of the live handle point, and the drawer is open
0.03-0.14 m. The teacher closes the gripper again on the same bar, pulls straight back (-x) to T4_TARGET (0.17 m,
the pull clipped to 0.03-0.10 m), releases, rises 6 cm, backs off 6 cm, and goes home (the release_up/back of
oracle.pull_drawer). Offline, on the B0 traces (actions[:,15] > .5 = open), this trigger fires on 7 of the 8
confirmation failures and the 1 development failure (9577 released at 0.133 m; that is now inside 0.14). The collector
still verifies each correction the same way: success_original after the takeover, no reset, and the replay state checks.
Usage: make_collector.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "followup/code/iter_recap_drawer_followup.py"
SRC_SHA = "8a6dd454cf0402ea29b652dfd148621108fa1790442763729f159be20e5ade91"
OUT = HERE / "repair_t4_collector.py"
OLD_RULE_HEAD = 'def failure_evidence(history, contexts, task):\n    """Released partial pull, then measured stalled travel and empty retreat."""\n'
OLD_PLAN_HEAD = 'def recovery_plan(o, context):\n    """Regrasp live handle and pull only the missing travel, never close/reset drawer."""\n'
NEW_RULE = '''def failure_evidence(history, contexts, task):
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
'''
NEW_PLAN_HEAD = 'def _frozen_v1_recovery_plan(o, context):\n    """Regrasp live handle and pull only the missing travel, never close/reset drawer."""\n'
EDITS = [
    ('"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling."""\n',
     '"""Replay a failed TRAIN prefix, then scripted recovery without reset or relabeling.\n\n'
     'TASK-390 T4 recipe v2 (t4-repair/make_collector.py lists every change): the trigger is the policy\'s own early\n'
     'release of the handle (t4_release_short_v2) and the plan continues the pull without re-grasping. The frozen v1\n'
     'trigger and plan are kept under _frozen_v1_* names and are not called."""\n'
     'T4_CLOSED_STEPS, T4_NEAR, T4_MIN_TRAVEL, T4_MAX_TRAVEL, T4_TARGET = 12, .06, .03, .14, .17\n'),
    (OLD_RULE_HEAD, NEW_RULE),
    (OLD_PLAN_HEAD, NEW_PLAN_HEAD),
    ('"episode_id": f"iter-drawer-followup-v1-{m[\'task\']}-{m[\'seed\']}"', '"episode_id": f"iter-t4-release-repair-v2-{m[\'task\']}-{m[\'seed\']}"'),
    ('"collector_kind": "iter_recap_drawer_followup_v1"', '"collector_kind": "iter_recap_t4_release_repair_v2"'),
]


def render():
    text = SRC.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SRC_SHA:
        raise SystemExit("frozen T4 drawer collector changed")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("repair_t4_collector.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("repair_t4_collector.py", hashlib.sha256(t.encode()).hexdigest())
