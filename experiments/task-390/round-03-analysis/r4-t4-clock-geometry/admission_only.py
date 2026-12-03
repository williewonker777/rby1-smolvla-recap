"""CPU preflight for T4/4037; not a simulator, authorization gate, or controller."""

import numpy as np

from check import CLOCK, E, HERE, load, need, parent_arrays, sha, validate_true_clock


SEED = 4037
MIN_APERTURE_M = .040
MAX_APERTURE_M = .045
JOINTS = ("gripper_finger_l1", "gripper_finger_l2")


def exact_evidence():
    static = HERE / "static-clock-geometry.json"
    aperture = HERE / "interval-corner-audit.json"
    timing = load(HERE / "measured-history-timing-screen.json")
    d = load(static)
    x = load(aperture)
    need(timing["prefer_first_if_later_scientifically_authorized"] == SEED and
         timing["static_input_sha256"] == sha(static) and timing["aperture_input_sha256"] == sha(aperture)
         and x["source"]["discrete_geometry_probe_sha256"] == sha(static)
         and x["actual_interventions_or_successes"] == d["new_corrections_or_successes"] == 0,
         "not the bound, entirely prospective T4 evidence")
    clearance = next(c for c in x["cases"] if c["seed"] == SEED)["intervals"]
    need(clearance[0]["low_m"] == MIN_APERTURE_M and clearance[0]["high_m"] == MAX_APERTURE_M
         and clearance[0]["clear"] == 41 and clearance[1]["clear"] < 41,
         "narrow verified static aperture envelope not present")
    states, h, ctx, targets, provenance = parent_arrays(SEED, d["source"]["scene_sha256"])
    validate_true_clock(h, ctx, CLOCK)
    cap = E / "round-03-acquisition" / "autonomous" / "train" / "T4" / f"seed-{SEED}"
    with np.load(cap / "execution.npz", allow_pickle=False) as p:
        actions = p["actions"][:CLOCK].copy()
    return (states[:CLOCK+1], actions, targets[:CLOCK], h[:CLOCK+1], ctx[:CLOCK+1], provenance)


def decision(witness, *, t, states16, applied_actions16, simulator_targets, observations, drawer_context,
             measured_joint_positions):
    """Returns a *shape-level admission witness* only; caller must separately gate actual science/meter.

    An eventual live adapter must supply signed measured joint positions from the
    simulator feedback, not the command target or the saved 16-axis grip bit.
    """
    if t != CLOCK:
        return None, "not_exact_native_50_query"
    q, u, target, h, ctx, _ = witness
    observed = (states16, applied_actions16, simulator_targets, observations)
    if not all(np.array_equal(expected, supplied) for expected, supplied in zip((q, u, target, h), observed, strict=True)):
        return None, "different_original_states_or_applied_controls"
    if drawer_context != ctx:
        return None, "different_measured_drawer_history"
    if not isinstance(measured_joint_positions, dict) or not all(j in measured_joint_positions for j in JOINTS):
        return None, "missing_live_finger_positions"
    l, r = (measured_joint_positions[j] for j in JOINTS)
    if (not isinstance(l, (int,float,np.floating)) or not isinstance(r, (int,float,np.floating)) or
            isinstance(l,bool) or isinstance(r,bool) or not np.isfinite([l,r]).all() or
            not (MIN_APERTURE_M <= -l <= MAX_APERTURE_M and MIN_APERTURE_M <= r <= MAX_APERTURE_M)):
        return None, "outside_static_aperture_envelope"
    return dict(task="T4", seed=SEED, original_query=CLOCK, measured_left_fingers_m=[float(l),float(r)],
                no_physics_or_motor_operation_here=True, physical_intervention_authorized=False), None
