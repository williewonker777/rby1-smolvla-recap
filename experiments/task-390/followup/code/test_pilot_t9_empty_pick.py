"""Synthetic control-flow tests only; actual T9 replay remains separately metered."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import pilot_t9_empty_pick as pilot


class ScriptedStub:
    def __init__(self, abort_at):
        self.abort_at = abort_at
        self.env = self
        self.grip_open = {"left": False, "right": True}
        self.active = {"left": False, "right": False}
        self.pos = np.array([.456, .319, .914])
        self.bowl = np.array([.515, .376, .749, .773])
        self.drawer = .172
        self.inside = False

    def tcp(self, side):
        return self.pos.copy(), np.eye(3)

    def object_center(self, obj):
        return self.bowl.copy()

    def drawer_travel(self, link):
        return self.drawer

    def drawer_inside(self, link):
        return [.6, 0., .756]

    def grip(self, side, close, seconds, stage):
        self.grip_open[side] = not close
        self.stage = stage
        yield

    def move(self, side, target, R, speed, stage):
        self.stage = stage
        if self.abort_at != "clearance":
            self.pos = target.copy()
        yield

    def pinned_nominal_plan(self):
        self.stage = "bowl:carry"
        if self.abort_at != "empty_lift":
            self.bowl[2] = .92
            self.pos = self.bowl[:3] + [-.085, 0., .015]
        yield
        self.stage = "bowl:place"
        yield
        self.stage = "drawer:close_fingers"
        self.grip_open["left"] = False  # proposed, not yet applied
        if self.abort_at != "no_deposit":
            self.bowl = np.array([.6, .00, .780, .804])
            self.inside = True
        yield


@pytest.mark.parametrize("abort_at", ("clearance", "empty_lift", "no_deposit", None))
def test_teacher_vetoes_post_grasp_and_post_place_when_unsupported(monkeypatch, abort_at):
    o = ScriptedStub(abort_at)
    monkeypatch.setitem(sys.modules, "oracle", SimpleNamespace(PLANS={"T9": lambda draft: draft.pinned_nominal_plan()}))
    route = pilot.recovery_plan(o, {"bowl": o.bowl[:3].tolist(), "progress": o.drawer},
                               lambda env: {"inside": env.inside})
    tracked = []
    for _ in range(9):
        try:
            next(route)
        except StopIteration:
            break
        tracked.append(o.stage)
    if abort_at is None:
        assert tracked == ["t9_empty_pick_open", "t9_empty_pick_clear", "bowl:carry", "bowl:place", "drawer:close_fingers"]
    else:
        assert tracked[-1] == f"t9_empty_pick_guard_abort:{abort_at}"
        assert "drawer:close_fingers" not in tracked
        assert o.grip_open["left"]


def test_registered_4028_source_cannot_feed_current_round():
    _, registry = pilot.binding()
    assert registry["max_trials"] == 1 and registry["no_reset"]
    assert registry["first_measured_guard"]["action_index"] == 100
    assert not registry["evaluation_use"] and "never frozen Round01/Round02" in registry["permitted_use"]


def test_replacement_preserves_next_stock_decision_without_widening_physical_gate():
    d = pilot.d
    h, c, _, _ = d.inspect_trace(4028, d.load(d.E/"branch-index.json"))
    assert d.failure_evidence(h[:95], c[:95], "T9") is not None
    assert pilot.grid_guard(h[:95], c[:95], "T9") is None  # alert during consumed queue
    assert d.first_trigger(h[:100], c[:100], pilot.grid_guard) == (None, None)
    t, proof = d.first_trigger(h[:101], c[:101], pilot.grid_guard)
    assert t == 100 and proof["remaining_actions"] == 944
    assert proof["min_tcp_bowl_gap_m"] > .177 and proof["drawer_drift_m"] == 0


def test_t4_next_grid_is_not_the_already_verified_branch():
    t4 = pilot.clock.t4_original_witness()
    assert t4["earliest_physical_success_proven_at"] == 180 and t4["next_stock_replan_at"] == 200
    before, after = t4["at_physical_repair_start"], t4["at_next_original_replan"]
    assert before["drawer_travel"] == after["drawer_travel"]
    assert after["tcp_handle_distance"] > before["tcp_handle_distance"]+.23 and t4["treatment_unproven_on_grid"]
