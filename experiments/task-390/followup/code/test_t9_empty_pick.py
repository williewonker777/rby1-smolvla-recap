"""Exercise the prospective guard on real train replays and failure controls."""
import copy

import numpy as np
import pytest

import t9_empty_pick as d


@pytest.fixture(scope="module")
def observed():
    h, c, _, _ = d.inspect_trace(4028, d.load(d.E/"branch-index.json"))
    return h[:95], c[:95]


def test_real_four_parent_replays():
    report = d.analyze()
    assert (report["new_physical_trial"], report["training_labels_written"], report["policy_evaluation_use"]) == (False, False, False)
    rows = {r["seed"]: r for r in report["rows"]}
    assert {s: r["candidate_action_index"] for s, r in rows.items()} == {4025: None, 4026: None, 4028: 94, 4029: None}
    assert rows[4025]["observed_exact_parent_actions"] == rows[4025]["existing_takeover"] == 362
    assert rows[4028]["inside_frames"] == 0 and rows[4028]["first_closed_index"] == 378
    assert all(rows[s]["naive_then_lift"] for s in (4025, 4026, 4029))


def test_before_after_action_index(observed):
    h, c = observed
    assert d.first_trigger(h[:-1], c[:-1], d.failure_evidence) == (None, None)
    t, proof = d.first_trigger(h, c, d.failure_evidence)
    assert t == 94 and proof["remaining_actions"] == 950
    assert proof["closest_closed_attempt_m"] < .052
    assert proof["min_vertical_gap_m"] > .130
    assert proof["min_drawer_travel_m"] == pytest.approx(.17222142219543457)


@pytest.mark.parametrize("reason", ("already_inside", "already_closed", "actual_lift", "moving_bowl", "closing_drawer",
                                    "open_hand", "hand_not_separated", "bad_state", "wrong_task"))
def test_no_takeover_when_a_required_fact_is_missing(observed, reason):
    h, c = observed[0].copy(), copy.deepcopy(observed[1])
    if reason == "already_inside":
        c[55]["inside"] = True
    elif reason == "already_closed":
        c[55]["closed"] = True
    elif reason == "actual_lift":
        c[55]["bowl"][2] += .050
    elif reason == "moving_bowl":
        c[-1]["bowl"][1] += .007
    elif reason == "closing_drawer":
        c[-1]["progress"] -= .010
    elif reason == "open_hand":
        h[-2, 0] = 1
    elif reason == "hand_not_separated":
        h[-1, 3] = c[-1]["bowl"][2]+.100
    elif reason == "bad_state":
        h[-1, 2] = np.nan
    assert d.failure_evidence(h, c, "T7" if reason == "wrong_task" else "T9") is None


def test_remaining_action_budget_is_not_extended(observed):
    h, c = observed
    repeats = 1+d.HORIZON-d.MIN_REMAINING-len(h)+1
    late = np.concatenate((h[:-d.WINDOW], np.repeat(h[-d.WINDOW:-d.WINDOW+1], repeats, axis=0), h[-d.WINDOW:]))
    late_context = c[:-d.WINDOW] + [c[-d.WINDOW]]*repeats + c[-d.WINDOW:]
    assert d.HORIZON-(len(late)-1) < d.MIN_REMAINING
    assert d.failure_evidence(late, late_context, "T9") is None
