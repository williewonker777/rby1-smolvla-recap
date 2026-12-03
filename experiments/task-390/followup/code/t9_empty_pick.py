"""Read-only T9 TRAIN analysis, with an isolated prospective replay detector.

No Isaac import or launch, no learning, and no screen/confirmation files.
All per-frame findings come from the exact parent prefix of audited replays.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


E = Path(__file__).resolve().parents[2]
R1 = "c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061"
SEEDS = (4025, 4026, 4028, 4029)
HORIZON = 1044
WINDOW = 9
MIN_REMAINING = 600


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def need(test, message):
    if not test:
        raise ValueError(message)


def failure_evidence(history, contexts, task):
    """Sufficient evidence of one narrow empty-pick mode, not every failed T9."""
    stop = len(history)
    if (task != "T9" or stop < WINDOW or len(contexts) != stop
            or HORIZON - (stop - 1) < MIN_REMAINING):
        return None
    h = np.asarray(history, dtype=float)
    if (h.shape != (stop, 13) or not np.isfinite(h).all()
            or not np.isin(h[:, 0], (0.0, 1.0)).all()):
        return None
    if not np.all(h[-WINDOW:, 0] == 0):
        return None
    if any(c["inside"] or c["closed"] for c in contexts):
        return None
    opens = np.flatnonzero(h[:, 0] == 1)
    if not len(opens):
        return None  # No observed open-to-close attempt.
    close = int(opens[-1]) + 1
    b = np.asarray([c["bowl"] for c in contexts], dtype=float)
    q = np.asarray([c["progress"] for c in contexts], dtype=float)
    if b.shape != (stop, 3) or not np.isfinite(b).all() or not np.isfinite(q).all():
        return None
    delta = h[:, 1:4] - b
    dist = np.linalg.norm(delta, axis=1)
    lift = b[:, 2] - b[0, 2]
    max_lift = float(np.max(lift))
    min_gap = float(np.min(delta[-WINDOW:, 2]))
    min_sep = float(np.min(dist[-WINDOW:]))
    closest = float(np.min(dist[close:]))
    table_z = float(np.max(np.abs(lift[-WINDOW:])))
    bowl_motion = float(np.max(np.linalg.norm(b[-WINDOW:] - b[-WINDOW], axis=1)))
    drawer_drift = float(np.max(np.abs(q[-WINDOW:] - q[0])))
    drawer_min = float(np.min(q[-WINDOW:]))
    if (max_lift >= 0.030 or min_gap < 0.120 or min_sep < 0.150 or closest >= 0.100
            or table_z > 0.004 or bowl_motion > 0.004 or drawer_drift > 0.008
            or drawer_min < 0.155):
        return None
    return dict(rule="t9_empty_pick_before_close_v1", task=task, window=WINDOW,
                close_index=close, action_index=stop-1, remaining_actions=HORIZON-(stop-1),
                max_bowl_lift_m=max_lift, min_vertical_gap_m=min_gap,
                min_tcp_bowl_gap_m=min_sep, closest_closed_attempt_m=closest,
                max_table_height_error_m=table_z, bowl_motion_m=bowl_motion,
                drawer_drift_m=drawer_drift, min_drawer_travel_m=drawer_min,
                history=h[-WINDOW:].tolist(), contexts=list(contexts[-WINDOW:]))


def first_trigger(h, c, fn):
    for i in range(len(h)):
        proof = fn(h[:i+1], c[:i+1], "T9")
        if proof is not None:
            return i, proof
    return None, None


def vanilla_detector():
    code = E/"code/repair_round01_grasp.py"
    spec = importlib.util.spec_from_file_location(code.stem, code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.failure_evidence, sha(code)


def inspect_trace(seed, index):
    original = E/"autonomous/train/T9"/f"seed-{seed}"
    replay = E/"repairs/partial/train/T9"/f"seed-{seed}"
    [original_receipt] = [r for r in index["new_parents"] if (r["task"], r["seed"]) == ("T9", seed)]
    [replay_receipt] = [r for r in index["records"] if (r["task"], r["seed"]) == ("T9", seed)
                        and Path(r["path"]) == replay]
    p, r = load(original/"manifest.json"), load(replay/"manifest.json")
    need(Path(original_receipt["path"]) == original and Path(r["parent"]) == original
         and p["split"] == r["split"] == "train" and p["action_source"] == "autonomous_policy"
         and p["task"] == r["task"] == "T9" and p["seed"] == r["seed"] == seed
         and p["success_original"] is False and p["horizon"] == r["horizon"] == HORIZON
         and p["executed_actions"] == HORIZON and p["policy"]["sha256"] == r["policy"]["sha256"] == R1,
         "not the original registered TRAIN failure")
    for name, key in (("manifest.json", "manifest_sha256"), ("execution.npz", "execution_sha256")):
        need(sha(original/name) == original_receipt[key]
             and r["parent_"+key] == original_receipt[key]
             and sha(replay/name) == replay_receipt["all_files_sha256"][name], "recorded trace changed")
    cut = replay_receipt["cut"]
    need(cut == r["prefix_actions"] and r["no_reset_after_takeover"] is True, "prior cut drift")
    actions = HORIZON if cut is None else cut
    frames = HORIZON if cut is None else cut+1  # the pre-action state at takeover is still policy-only
    with np.load(original/"execution.npz", allow_pickle=False) as a, np.load(replay/"execution.npz", allow_pickle=False) as x:
        need(np.array_equal(a["states"][:frames], x["states"][:frames])
             and np.array_equal(a["actions"][:actions], x["actions"][:actions])
             and np.array_equal(a["simulator_targets"][:actions], x["simulator_targets"][:actions])
             and not x["controller"][:actions].any(), "not an exactly aligned parent prefix")
        h = x["diagnostics"][:frames]
        c = [json.loads(v) for v in x["fixture_context"][:frames]]
        need(h.shape == (frames, 13) and len(c) == frames and np.isfinite(h).all()
             and np.all(np.diff(h[:, 11]) > 0)
             and all(row["object"] == "Drawer003" and row["side"] == "left" for row in c),
             "pose/predicate columns incomplete")
    return h, c, original_receipt, replay_receipt


def analyze():
    index_path = E/"branch-index.json"
    index = load(index_path)
    need(index["complete"] is True, "not a completed acquisition index")
    generic, generic_sha = vanilla_detector()
    output = []
    for seed in SEEDS:
        h, c, p, r = inspect_trace(seed, index)
        b = np.asarray([row["bowl"] for row in c])
        inside = np.flatnonzero([row["inside"] for row in c])
        closed = np.flatnonzero([row["closed"] for row in c])
        q = np.asarray([row["progress"] for row in c])
        t, proof = first_trigger(h, c, failure_evidence)
        g = h.copy()
        g[:, 4:7] = b
        g[:, 12] = np.linalg.norm(h[:, 1:4] - b, axis=1)
        naive, _ = first_trigger(g, c, lambda hh, cc, task: generic(hh))
        rise = b[:, 2] - b[0, 2]
        output.append(dict(task="T9", seed=seed, observed_exact_parent_actions=len(h)-(r["cut"] is not None),
                           observed_exact_parent_states=len(h), original_policy=p["path"],
                           original_execution_sha256=p["execution_sha256"],
                           observed_replay=r["path"], replay_execution_sha256=r["all_files_sha256"]["execution.npz"],
                           existing_takeover=r["cut"], previous_repair_success=r["success_original"],
                           max_bowl_lift_m=float(np.max(rise)), max_bowl_lift_index=int(np.argmax(rise)),
                           first_inside_index=int(inside[0]) if len(inside) else None, inside_frames=len(inside),
                           first_closed_index=int(closed[0]) if len(closed) else None, closed_frames=len(closed),
                           initial_drawer_travel_m=float(q[0]), last_observed_drawer_travel_m=float(q[-1]),
                           naive_empty_pick_index=naive,
                           naive_then_lift=bool(naive is not None and np.max(rise[naive:]) >= .030),
                           candidate_action_index=t, candidate_proof=proof))
    return dict(kind="audited-training-only-t9-discovery-v1", parent_index_sha256=sha(index_path),
                source_sha256=sha(Path(__file__)), naive_detector_sha256=generic_sha,
                horizon=HORIZON, raw_measured_observations=True, new_physical_trial=False,
                training_labels_written=False, policy_evaluation_use=False, rows=output,
                scope_note="4027 succeeded; no physics-predicate replay exists for this control. "
                           "Candidate discovery is not out-of-sample detector validation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write once to an unused local result file; default stdout.")
    args = parser.parse_args()
    result = json.dumps(analyze(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(result, end="")
    else:
        with args.output.open("x") as stream:
            stream.write(result)


if __name__ == "__main__":
    main()
