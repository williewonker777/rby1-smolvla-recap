"""Read-only actual prepared-state and stage-specific success proof for T7 / T9."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

N = Path(__file__).resolve().parents[2]
E = N.parent
REG = N/"repair-registration.json"
OUT = Path(__file__).with_name("audit.json")
ACTION_STEPS = 50


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def physical(task, seed):
    """Bind exact original states/actions/targets and actual metered trial."""
    ap = N/"replay-audits"/f"{task}-{seed}.json"
    a = load(ap)
    parent, child = (Path(a[k]) for k in ("parent", "child"))
    p, c = (load(d/"manifest.json") for d in (parent, child))
    t, h = c["prefix_actions"], c["horizon"]
    usage = E/"logs"/f"repair-r02-{task}-{seed}-usage.json"
    u = load(usage)
    require((a["task"], a["seed"]) == (p["task"], p["seed"]) == (c["task"], c["seed"]) == (task, seed)
            and p["split"] == c["split"] == "train" and p["success_original"] is False
            and c["success_original"] is a["original_success"] and c["prefix_actions"] == a["cut"]
            and p["n_action_steps"] == c["n_action_steps"] == ACTION_STEPS and p["policy"] == c["policy"]
            and p["horizon"] == h and p["executed_actions"] == h
            and a["repair_registration_sha256"] == sha(REG)
            and a["files_sha256"]["execution.npz"] == sha(child/"execution.npz")
            and sha(parent/"execution.npz") == c["parent_execution_sha256"]
            and sha(parent/"manifest.json") == c["parent_manifest_sha256"] and c["no_reset_after_takeover"] is True
            and u["exit_code"] == 0 and not u["error"] and u["samples"] > 0 and u["device_peak_mib"] <= 15000,
            "not the metered original TRAIN replay")
    with np.load(parent/"execution.npz", allow_pickle=False) as x, np.load(child/"execution.npz", allow_pickle=False) as y:
        end = len(y["states"])
        upto = t if t is not None else end
        require(end == c["executed_actions"] and end-upto == a["teacher_actions"]
                and np.array_equal(x["states"][:min(upto+1, end)], y["states"][:min(upto+1, end)])
                and np.array_equal(x["actions"][:upto], y["actions"][:upto])
                and np.array_equal(x["simulator_targets"][:upto], y["simulator_targets"][:upto])
                and np.array_equal(y["controller"], np.arange(end) >= upto) and a["error"] == 0,
                "prefix state, action, or motor target changed")
        hist, ctx = y["diagnostics"], [json.loads(v) for v in y["fixture_context"]]
        require(hist.shape == (end, 13) and len(ctx) == end and np.isfinite(hist).all(),
                "missing simultaneous physical evidence")
    return a, h, hist, ctx, dict(replay_audit=sha(ap), metered_receipt=sha(usage))


def flags(ctx, name):
    return np.asarray([r[name] for r in ctx], bool)


def observed_t7_guard(h, ctx, horizon):
    """Candidate entry only, scoped to an already-open stock 50-step decision.

    Uses the original both-hands-away and no-gripper-force predicate and a
    newly stabilized lost bowl. The original official outcome is untouched.
    """
    t = len(h)-1
    if (t % ACTION_STEPS or t < 20 or len(ctx) != len(h) or horizon-t < 550
            or flags(ctx, "inside").any() or not flags(ctx[-21:], "opened").all()
            or not flags(ctx[-9:], "far").all() or not np.all(h[-9:, 0] == 0)):
        return None
    b = np.asarray([v["bowl"] for v in ctx], float)
    q = np.asarray([v["progress"] for v in ctx], float)
    dz = b[:, 2]-b[0, 2]
    if (not np.isfinite(b).all() or not np.isfinite(q).all() or np.ptp(q[-21:]) > .003
            or np.max(dz) < .050 or np.max(np.abs(dz[-9:])) > .004
            or np.max(np.linalg.norm(b[-9:]-b[-9], axis=1)) > .004):
        return None
    return dict(t=t, remaining_actions=horizon-t, last_sustained_bowl_clearance_samples=9,
                prior_bowl_rise_index=int(np.argmax(dz)), max_prior_bowl_rise_m=float(np.max(dz)),
                current_table_height_error_m=float(np.max(np.abs(dz[-9:]))),
                latest_open_drawer_m=float(q[-1]), last_drawer_progress_range_m=float(np.ptp(q[-21:])),
                min_recent_bowl_distance_from_left_tcp_m=float(np.min(np.linalg.norm(h[-9:, 1:4]-b[-9:], axis=1))))


def audit():
    a, H, h, ctx, src = physical("T7", 4032)
    require(a["cut"] is None and not a["original_success"] and len(h) == H and not flags(ctx, "inside").any(),
            "T7 historical no-takeover scope changed")
    b = np.asarray([v["bowl"] for v in ctx]); dz = b[:, 2]-b[0, 2]
    opened = np.flatnonzero(flags(ctx, "opened"))
    peak = int(np.argmax(dz))
    settle = next(t for t in range(peak+1, len(ctx)-8) if np.all(np.abs(dz[t:t+9]) <= .004))
    candidate = next((p for t in range(0, H, ACTION_STEPS)
                      if (p:=observed_t7_guard(h[:t+1], ctx[:t+1], H))), None)
    require(candidate is not None and candidate["t"] == 450 and flags(ctx[139:], "opened").all(),
            "measured proposal no longer matches original state")
    t7 = {"task": "T7", "seed": 4032, "original_failed": True, "all_original_actions_replayed": H,
          "true_open_count": len(opened), "first_true_open": int(opened[0]), "observed_inside_frames": 0,
          "lift_peak_index": peak, "lift_peak_m": float(dz[peak]), "settled_table_window_first_index": settle,
          "candidate_decision_state": candidate, "new_recovery_physical_outcome": None, "source": src}

    a, H, h, ctx, src = physical("T9", 4031)
    t = a["cut"]
    require(t == 499 and a["original_success"] and flags(ctx[t:], "inside").all() and flags(ctx, "closed")[-1],
            "repair did not retain a placed bowl and close the original drawer")
    q = np.asarray([v["progress"] for v in ctx])
    t9 = {"task": "T9", "seed": 4031, "original_failed": True, "actual_repair_passed": True,
          "prefix_actions_unchanged": t, "actual_corrective_actions": a["teacher_actions"],
          "open_drawer_at_switch_mm": float(q[t]*1000), "last_pre_terminal_drawer_open_mm": float(q[-1]*1000),
          "bowl_remained_inside_on_every_teacher_observation": True,
          "final_observed_inside_closed_and_far": all(ctx[-1][k] for k in ("inside", "closed", "far")), "source": src}
    return {"kind": "actual-component-repair-training-witness-v1", "no_new_simulator_or_training": True,
            "unchanged_benchmark": True, "source": str(Path(__file__).resolve()), "source_sha256": sha(Path(__file__)),
            "cases": [t7, t9]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    s = json.dumps(audit(), indent=2, allow_nan=False, sort_keys=True)+"\n"
    if a.write:
        with OUT.open("x") as f:
            f.write(s)
    else:
        print(s, end="")
