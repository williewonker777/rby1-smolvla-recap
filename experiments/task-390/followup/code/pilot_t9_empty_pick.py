"""One optional TRAIN-only 50-action-grid trial; outside frozen Round01/02 inputs."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import sys
import time

import numpy as np

import replan_repair_witness as clock
import t9_empty_pick as d


E = d.E
S = E/"followup"
P = E.parents[1]/"workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer"
NAME = "t9-grid-empty-pick-4028"
PARENT = E/"autonomous/train/T9/seed-4028"
OUTPUT = S/"repairs"/NAME
CHILD = OUTPUT/"train/T9/seed-4028"
BASE = E/"code/repair_round01_partial.py"
WITNESS = S/"train-diagnostics/T9-empty-pick.json"
OFFGRID = S/"actor-correction-probe/superseded-t9-t94-plan/registration.json"
REG = S/"registrations"/f"{NAME}.json"
STARTED = S/"registrations"/f"{NAME}-trial-started.json"
AUDIT = S/"audited"/f"{NAME}.json"
METER = E/"logs"/f"repair-{NAME}-usage.json"
COMMAND = E/"logs"/f"repair-{NAME}-command.txt"


def grid_guard(h, contexts, task):
    if not len(h) or (len(h) - 1) % clock.CHUNK:
        return None
    return d.failure_evidence(h, contexts, task)


def save_new(path, doc):
    with path.open("x") as out:
        json.dump(doc, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def binding():
    report = d.load(WITNESS)
    d.need(report == d.analyze(), "training witness changed")
    grid_report = d.load(clock.OUT)
    d.need(grid_report == clock.analyze(), "stock replanning witness changed")
    [case] = [row for row in report["rows"] if row["seed"] == 4028]
    [next_grid] = [row for row in grid_report["two_exact_parent_witnesses"] if row["task"] == "T9" and row["seed"] == 4028]
    p = d.load(PARENT/"manifest.json")
    d.need(p["train_eligible"] is True and p["success_original"] is False
           and case["existing_takeover"] is None and case["candidate_action_index"] == next_grid["earliest_measured_trigger"]
           and d.sha(OFFGRID) == "33ae509c7f271c88e5476e5f1a9992162a0b2e4854415c8e2d5f6dd1f97f21f6"
           and not (E/"logs/repair-t9-empty-pick-4028-command.txt").exists()
           and not (S/"repairs/t9-empty-pick-4028").exists()
           and not (S/"registrations/t9-empty-pick-4028-trial-started.json").exists(),
           "expected audited T9 TRAIN no-takeover failure")
    proposal = next_grid["next_replan_guard"]
    original_h, original_c, *_ = d.inspect_trace(4028, d.load(E/"branch-index.json"))
    d.need(d.first_trigger(original_h, original_c, grid_guard) == (100, proposal), "earliest scheduled valid guard changed")
    frozen = {str(P/path): sha for path, sha in p["sources_sha256"].items()}
    d.need(all(d.sha(Path(path)) == sha for path, sha in frozen.items()), "runtime drift from original")
    for path in (Path(__file__).resolve(), Path(d.__file__).resolve(), Path(clock.__file__).resolve(), BASE, P/"vla_lab/scripts/oracle.py",
                 P/"scripts/success_original.py", P/"scripts/vendor/original_predicates.py",
                 S/"code/qualify_repair.py", E/"code/audit_acquisition.py"):
        frozen[str(path)] = d.sha(path)
    return p, dict(kind="one-training-only-t9-grid-empty-pick-pilot-v2", task="T9", seed=4028, horizon=d.HORIZON,
                   parent=str(PARENT), output=str(OUTPUT), child=str(CHILD), max_trials=1, no_reset=True,
                   prior_training_witness_sha256=d.sha(WITNESS), action_grid_witness_sha256=d.sha(clock.OUT), chunk_size=clock.CHUNK,
                   superseded_unexecuted_off_grid_plan_sha256=d.sha(OFFGRID), parent_manifest_sha256=d.sha(PARENT/"manifest.json"),
                   parent_execution_sha256=d.sha(PARENT/"execution.npz"), sources=frozen,
                   first_measured_guard=proposal,
                   permitted_use="future training only after actual replay+audit; never frozen Round01/Round02",
                   evaluation_use=False)


def read_registration():
    m, expected = binding()
    reg = d.load(REG)
    d.need(reg == dict(expected, registered_unix_ns=reg["registered_unix_ns"]), "pilot registration drift")
    return m, reg


def clear_ok(tcp, start_tcp, bowl, start_bowl, drawer, start_drawer):
    return (tcp[2] >= .995 and np.linalg.norm(tcp[:2]-start_tcp[:2]) <= .015
            and np.linalg.norm(bowl-start_bowl) <= .005 and abs(drawer-start_drawer) <= .006)


def held_ok(tcp, bowl, start_bowl):
    return bowl[2]-start_bowl[2] >= .055 and np.linalg.norm(tcp-bowl) <= .130


def deposited_ok(inside, bowl, floor, drawer, start_drawer):
    return bool(inside and drawer >= .150 and abs(drawer-start_drawer) <= .015
                and abs((bowl[2] - floor[2]) - (bowl[3] - bowl[2])) <= .025)


def recovery_plan(o, context, component_state):
    from oracle import PLANS
    side = "left"
    o.desired = {s: o.env.tcp(s) for s in ("left", "right")}
    p, r = o.desired[side]
    start_bowl = np.asarray(context["bowl"])
    start_drawer = context["progress"]

    def hold(reason):
        o.desired[side] = o.env.tcp(side)
        o.active[side] = True
        o.stage = "t9_empty_pick_guard_abort:" + reason
        while True:
            yield

    yield from o.grip(side, False, .4, stage="t9_empty_pick_open")
    yield from o.move(side, np.r_[p[:2], 1.030], r, speed=.075, stage="t9_empty_pick_clear")
    if not clear_ok(o.env.tcp(side)[0], p, o.env.object_center("bowl")[:3], start_bowl,
                    o.env.drawer_travel("Drawer003"), start_drawer):
        yield from hold("clearance")
    last_stage = None
    plan = PLANS["T9"](o)
    while True:
        applied_grip = o.env.grip_open[side]
        try:
            step = next(plan)
        except StopIteration:
            return
        if o.stage != last_stage and o.stage in ("bowl:carry", "bowl:place", "drawer:close_fingers"):
            bowl = o.env.object_center("bowl")
            if o.stage == "drawer:close_fingers":
                if not deposited_ok(component_state(o.env)["inside"], bowl, o.env.drawer_inside("Drawer003"),
                                    o.env.drawer_travel("Drawer003"), start_drawer):
                    o.env.grip_open[side] = applied_grip
                    yield from hold("no_deposit")
            elif not held_ok(o.env.tcp(side)[0], bowl[:3], start_bowl):
                o.env.grip_open[side] = applied_grip
                yield from hold("empty_lift")
        last_stage = o.stage
        yield step


def run(parent, output):
    m, r = read_registration()
    d.need(parent is not None and output is not None
           and parent.resolve() == PARENT and output.resolve() == OUTPUT and not CHILD.exists()
           and not CHILD.with_name("seed-4028.pending").exists(), "wrong or reused trial destination")
    latest_index = E/"next-round/repair-index.json"
    d.need(latest_index.is_file(), "run only after the registered latest repair phase")
    latest = d.load(latest_index)
    d.need(latest["complete"] is True and latest["valid_latest_behavior_rollouts"] == 50,
           "do not bypass the latest full repair phase")
    cmd = ["sim", "./run_python.sh", str(Path(__file__).resolve()), "run", "--parent", str(PARENT), "--output", str(OUTPUT)]
    d.need(COMMAND.is_file() and shlex.split(COMMAND.read_text()) == cmd, "use the metered simulator stage")
    save_new(STARTED, dict(registration_sha256=d.sha(REG), command_sha256=d.sha(COMMAND), started_unix_ns=time.time_ns()))
    spec = importlib.util.spec_from_file_location(BASE.stem, BASE)
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)

    def guard(h, contexts, task):
        proof = grid_guard(h, contexts, task)
        expect = r["first_measured_guard"]
        if proof is not None or len(h) - 1 >= expect["action_index"]:
            d.need(proof == expect, "live measured guard differs from earlier exact witness; do not take over")
        return proof

    collector.validate_parent = lambda unused: m
    collector.failure_evidence = guard
    collector.recovery_plan = lambda oracle, context: recovery_plan(oracle, context, collector.component_state)
    sys.argv = [str(BASE), "--parent", str(PARENT), "--output", str(OUTPUT)]
    collector.main()


def audit():
    sys.path[:0] = [str(E/"code"), str(E/"code/train-lib")]
    from audit_acquisition import audit_policy_run
    from build_recap_mixed import read_dataset
    from collect_recap_rollouts import validate_observation, validate_saved_dataset
    from qualify_repair import SHAPES, verify_arrays

    p, r = read_registration()
    record = d.load(STARTED)
    mf = CHILD/"manifest.json"
    m = d.load(mf)
    meter = d.load(METER)
    d.need(record["registration_sha256"] == d.sha(REG) and record["command_sha256"] == d.sha(COMMAND)
           and mf.stat().st_mtime_ns >= record["started_unix_ns"] >= r["registered_unix_ns"]
           and meter["exit_code"] == 0 and meter["error"] is None and meter["samples"] > 0
           and meter["device_peak_mib"] <= 15000 and not (CHILD/"error.json").exists(), "incomplete metered physical trial")
    audit_policy_run(m, parent=False)
    for key in ("task", "seed", "split", "horizon", "scene_sha256", "policy", "sources_sha256", "joint_names",
                "action_names", "instruction", "camera_keys", "physics_dt", "self_collision"):
        d.need(m[key] == p[key], "changed original " + key)
    d.need(m["action_source"] == "scripted_recovery" and m["no_reset_after_takeover"] is True
           and m["collector_sha256"] == r["sources"][str(BASE)] and m["parent"] == str(PARENT)
           and m["parent_manifest_sha256"] == r["parent_manifest_sha256"]
           and m["parent_execution_sha256"] == r["parent_execution_sha256"]
           and m["prefix_actions"] == r["first_measured_guard"]["action_index"]
           and m["failure_proof"] == r["first_measured_guard"], "unproven correction lineage")

    def first(x, task, limit):
        d.need(task == "T9", "wrong task")
        return d.first_trigger(x["diagnostics"][:limit], [json.loads(v) for v in x["fixture_context"][:limit]], grid_guard)

    with np.load(CHILD/"execution.npz", allow_pickle=False) as x, np.load(PARENT/"execution.npz", allow_pickle=False) as q:
        result = verify_arrays(m, p, x, q, first)
        d.need(result["error"] == 0.0, "not an exact state replay")
        if m["success_original"]:
            d.need({"bowl:carry", "bowl:place", "drawer:close_fingers"}.issubset(set(x["stages"]))
                   and not any("t9_empty_pick_guard_abort" in s for s in x["stages"]), "successful staged plan not proven")
        validate_saved_dataset(CHILD/"dataset", x["states"], x["actions"], SHAPES)
    with np.load(CHILD/"terminal_observation.npz", allow_pickle=False) as z:
        validate_observation(z["state"], z, SHAPES)
    [physical] = read_dataset(CHILD/"dataset")
    d.need(physical["numeric_sha256"] == result["numeric_sha256"] and physical["instruction"] == m["instruction"]
           and physical["row_count"] == m["executed_actions"], "different saved training observations/actions")
    files = {str(path.relative_to(CHILD)): d.sha(path) for path in sorted(CHILD.rglob("*")) if path.is_file()}
    save_new(AUDIT, dict(kind="t9-empty-pick-physical-audit-v1", task="T9", seed=4028, family="T9:4028",
                         parent=str(PARENT), child=str(CHILD), original_success=m["success_original"],
                         actor_positive_eligible=m["success_original"], evaluation_use=False,
                         registration_sha256=d.sha(REG), meter_sha256=d.sha(METER), files_sha256=files, **result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "verify", "run", "audit"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "register":
        d.need(not OUTPUT.exists() and not STARTED.exists(), "expected an unused trial namespace")
        _, r = binding()
        save_new(REG, dict(r, registered_unix_ns=time.time_ns()))
        print("REGISTERED", d.sha(REG))
    elif args.mode == "verify":
        read_registration()
        print("VERIFIED", d.sha(REG))
    elif args.mode == "run":
        run(args.parent, args.output)
    else:
        audit()


if __name__ == "__main__":
    main()
