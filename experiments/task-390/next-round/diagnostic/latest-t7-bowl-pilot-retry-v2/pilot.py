"""One operational-only retry of the unchanged TRAIN T7/4032 bowl intervention."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
N = HERE.parents[1]
E = N.parent
S = E / "followup"
sys.path[:0] = [str(S / "code"), str(N / "code"), str(N / "diagnostic/latest-components"),
                 str(E / "code"), str(E / "code/train-lib")]
import numpy as np
import pilot_t9_empty_pick as old
import t9_empty_pick as d
import audit_open_components as physical

P = old.P
BASE = old.BASE
PARENT = S / "next-behavior/autonomous/train/T7/seed-4032"
OUTPUT = HERE / "repairs"
CHILD = OUTPUT / "train/T7/seed-4032"
REG = HERE / "registration.json"
STARTED = HERE / "trial-started.json"
AUDIT = HERE / "physical-audit.json"
OLD = HERE.parent / "latest-t7-bowl-pilot"
LABEL = "repair-latest-t7-bowl-4032-retry-v2"
COMMAND = E / "logs" / (LABEL + "-command.txt")
METER = E / "logs" / (LABEL + "-usage.json")
R3 = "a0f4e44b77334fdea30381b791d1f224b4429f5afd7b48b61b609ff650655968"
def grid_guard(h, ctx, task):
    if task != "T7":
        return None
    proof = physical.observed_t7_guard(np.asarray(h), ctx, 1254)
    return dict(proof, action_index=proof["t"]) if proof is not None else None


def first_trigger(h, ctx, fn):
    for t in range(len(h)):
        proof = fn(h[:t+1], ctx[:t+1], "T7")
        if proof is not None:
            return t, proof
    return None, None

save_new = old.save_new


def operational_abort():
    """Allow one rerun only because the previous guard raised before any takeover."""
    partial = OLD / "repairs/train/T7/seed-4032.pending"
    old_final = partial.with_suffix("")
    attempt, old_reg = OLD / "trial-started.json", OLD / "registration.json"
    error = partial / "error.json"
    old_meter = E / "logs/repair-latest-t7-bowl-4032-usage.json"
    old_cmd = E / "logs/repair-latest-t7-bowl-4032-command.txt"
    measured = d.load(attempt)
    r, bug, usage = d.load(old_reg), d.load(error), d.load(old_meter)
    cut = r["first_measured_guard"]["action_index"]
    images = partial / "dataset/images"
    cameras = sorted(images.iterdir())
    expected = {f"frame-{i:06d}.png" for i in range(200)}
    d.need(d.sha(old_reg) == "110851bf299f33bb4a16e42638b220673431f87c7fb2ccbf9bd9d07c61986db1"
           and measured["registration_sha256"] == d.sha(old_reg)
           and measured["command_sha256"] == d.sha(old_cmd)
           and not old_final.exists() and not (OLD / "physical-audit.json").exists()
           and not (partial / "execution.npz").exists() and not (partial / "manifest.json").exists()
           and bug["usable"] is False and bug["error"] == "TypeError('list indices must be integers or slices, not tuple')"
           and "if failure_evidence(history, contexts" in bug["traceback"]
           and "np.all(h[-9:, 0] == 0)" in bug["traceback"]
           and usage["samples"] > 0 and usage["device_peak_mib"] <= 15000
           and cut == 450 and len(cameras) == 3
           and all({p.name for p in (camera / "episode-000000").glob("frame-*.png")} == expected
                   for camera in cameras), "no audited pre-takeover operational abort; retry forbidden")
    return dict(previous_prefix_only_images_per_camera=200, prior_teacher_actions=0,
                first_permitted_cut=cut,
                operational_bug="live list history lacked NumPy tuple indexing at action 200",
                evidence_sha256={str(p): d.sha(p) for p in (attempt, old_reg, error, old_meter, old_cmd)})


def binding():
    a, horizon, h, ctx, provenance = physical.physical("T7", 4032)
    p = d.load(PARENT / "manifest.json")
    d.need(a["parent"] == str(PARENT) and a["cut"] is None and a["original_success"] is False
           and horizon == len(h) == 1254 and a["teacher_actions"] == 0
           and p["policy"]["sha256"] == R3 and p["train_eligible"] is True
           and p["action_source"] == "autonomous_policy", "not exact failed R3 TRAIN replay")
    hits = [t for t in range(0, horizon, 50) if grid_guard(h[:t+1], ctx[:t+1], "T7")]
    t, proof = first_trigger(h, ctx, grid_guard)
    d.need(hits and hits[0] == 450 and t == 450, "measured stock-grid transfer changed")
    frozen = {str(P / path): sha for path, sha in p["sources_sha256"].items()}
    paths = [Path(__file__), HERE / "test_pilot.py", Path(old.__file__), Path(d.__file__), Path(old.clock.__file__),
             Path(physical.__file__), BASE, E / "runstage.bash", N / "code/eval_round2.py",
             N / "code/round2_repair.py", E / "code/evaluate_iteration.py",
             S / "code/qualify_repair.py", P / "vla_lab/scripts/build_recap_mixed.py",
             P / "vla_lab/scripts/oracle.py", P / "vla_lab/scripts/collect_recap_rollouts.py",
             P / "vla_lab/scripts/meter_human_study.py", P / "run_python.sh",
             PARENT / "manifest.json", PARENT / "execution.npz",
             N / "repair-registration.json", N / "replay-audits/T7-4032.json",
             N / "diagnostic/latest-components/audit.json", HERE / "recovery.py"]
    d.need(all(d.sha(Path(path)) == sha for path, sha in frozen.items()), "original source drift")
    frozen.update({str(path.resolve()): d.sha(path) for path in paths})
    previous = operational_abort()
    d.need(d.load(OLD / "registration.json")["first_measured_guard"] == proof
           and d.sha(HERE / "recovery.py") == d.sha(OLD / "recovery.py"),
           "operational retry changes the registered guard or recovery plan")
    return p, dict(kind="prospective-latest-t7-bowl-pilot-operational-retry-v2", task="T7", seed=4032,
                   previous_operational_abort=previous,
                   horizon=1254, max_trials=1, parent=str(PARENT), output=str(OUTPUT), child=str(CHILD),
                   behavior_policy_sha256=R3, stock_action_steps=50, first_measured_guard=proof,
                   parent_manifest_sha256=d.sha(PARENT / "manifest.json"),
                   parent_execution_sha256=d.sha(PARENT / "execution.npz"), sources=frozen,
                   replay_provenance=provenance, evaluation_use=False, no_reset=True,
                   permitted_use="future TRAIN only after physical audit; excluded from frozen Round02",
                   runtime_requires="terminal independently verified scientific Round02 rejection and one existing runstage meter",
                   unverified_live_entry="nine observed upright samples within 5 degrees of initial scene orientation; no orientation evidence in original trace")


def read_registration():
    p, expected = binding()
    r = d.load(REG)
    d.need(r == dict(expected, registered_unix_ns=r["registered_unix_ns"]), "registration drift")
    return p, r


def official_active():
    tmux = subprocess.run(["tmux", "has-session", "-t", "=task390-round02-supervisor"], capture_output=True)
    d.need(tmux.returncode in (0, 1), "cannot inspect official supervisor")
    if tmux.returncode == 0:
        return True
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if str(N / "code/eval_round2.py").encode() in args :
            return True
        if str(E / "runstage.bash").encode() in args and any(arg.startswith(b"eval-round2-") for arg in args):
            return True
    return False


def scientific_gate(ev, active):
    d.need(not active(), "official run active; no results inspected")
    result = ev.verify_result()
    d.need(result["status"] == "scientific" and result["phase"] in ("development", "confirmation"),
           "only terminal scientific rejection permits trial")
    r, p = ev.plan()
    totals = {name: ev.scores("development", name, r, p)[1] for name in ("candidate", "R1", "B0")}
    dev_pass = totals["candidate"] > totals["R1"] and totals["candidate"] >= totals["B0"]
    doc = d.load(Path(result["path"]))
    if result["phase"] == "development":
        d.need(not dev_pass and doc["detail"]["totals"] == totals
               and doc["detail"]["criterion_passed"] is False, "development rejection not reproduced")
    else:
        d.need(dev_pass, "confirmation without passing development")
        matrices = {name: ev.scores("confirmation", name, r, p)[0] for name in totals}
        r1 = list(ev.paired(matrices["candidate"], matrices["R1"]))
        b0 = list(ev.paired(matrices["candidate"], matrices["B0"]))
        passed = r1[0] >= 4.999999 and r1[1] > 0 and b0[0] >= 0 and b0[1] > -5
        d.need(not passed and doc["detail"]["passed"] is False
               and doc["detail"]["candidate_vs_R1_pp"] == r1
               and doc["detail"]["candidate_vs_B0_pp"] == b0, "confirmation rejection not reproduced")
    d.need(not active(), "official run restarted during verification")
    return dict(terminal=str(result["path"]), terminal_sha256=d.sha(Path(result["path"])))


def expected_command():
    return ["sim", "./run_python.sh", str(Path(__file__).resolve()), "run", "--parent", str(PARENT), "--output", str(OUTPUT)]


def require_meter():
    d.need(COMMAND.is_file() and shlex.split(COMMAND.read_text()) == expected_command()
           and not METER.exists(), "must be inside fresh registered meter")
    # A stale command receipt alone cannot authorize a direct Python launch.
    ancestors = []
    runstage_pids = []
    pid = os.getppid()
    while pid > 1:
        proc = Path("/proc") / str(pid)
        args = (proc / "cmdline").read_bytes().split(b"\0")
        ancestors.append(args)
        if str(E / "runstage.bash").encode() in args and LABEL.encode() in args:
            runstage_pids.append(pid)
        pid = int(next(line.split()[1] for line in (proc / "status").read_text().splitlines() if line.startswith("PPid:")))
    d.need(any(b"vla_lab/scripts/meter_human_study.py" in args and str(E / "logs" / LABEL).encode() in args for args in ancestors)
           and any(str(E / "runstage.bash").encode() in args and LABEL.encode() in args for args in ancestors),
           "missing live runstage and meter ancestors")
    lock = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap/human-correction-study/locks/simulator.lock"
    d.need(any((Path("/proc") / str(pid) / "fd/8").resolve() == lock.resolve() for pid in runstage_pids),
           "missing runstage-owned simulator lock")


def run(parent, output):
    p, r = read_registration()
    d.need(parent == PARENT and output == OUTPUT and not OUTPUT.exists() and not STARTED.exists(), "wrong or consumed single trial")
    import eval_round2 as ev
    terminal = scientific_gate(ev, official_active)
    require_meter()
    save_new(STARTED, dict(registration_sha256=d.sha(REG), command_sha256=d.sha(COMMAND), started_unix_ns=time.time_ns(), **terminal))
    spec = importlib.util.spec_from_file_location(BASE.stem, BASE)
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    def guard(h, ctx, task):
        proof = grid_guard(h, ctx, task)
        if proof is not None or len(h)-1 >= r["first_measured_guard"]["action_index"]:
            d.need(proof == r["first_measured_guard"], "live measured proof differs; no takeover")
            d.need(all(np.isfinite(c.get("upright_cos", np.nan)) and c["upright_cos"] >= np.cos(np.deg2rad(5)) for c in ctx[-9:]),
                   "missing upright stationary entry evidence; no takeover")
        return proof
    collector.validate_parent = lambda unused: p
    collector.failure_evidence = guard
    from recovery import recovery_plan, upright_cos, deposit_ok
    observe = collector.observe_target
    def observe_with_orientation(env, history):
        row, context = observe(env, history)
        context["upright_cos"] = upright_cos(env)
        bowl = env.object_center("bowl")
        entry = next(obj for obj in env.meta["objects"] if obj["name"] == "bowl")
        radius = (entry["aabb"][1][0]-entry["aabb"][0][0])/2
        floor = env.drawer_inside("Drawer001")
        rest = [env.handle_point("Drawer001")[0]+env.drawer_travel("Drawer001")+.045-radius-.007,
                floor[1], floor[2]+(bowl[3]-bowl[2])]
        context["deposit_geometry_ok"] = deposit_ok(context["inside"], bowl, rest)
        return row, context
    collector.observe_target = observe_with_orientation
    collector.recovery_plan = lambda o, c: recovery_plan(o, c, collector.component_state)
    sys.argv = [str(BASE), "--parent", str(PARENT), "--output", str(OUTPUT)]
    collector.main()


def audit():
    sys.path[:0] = [str(E/"code"), str(E/"code/train-lib")]
    from round2_repair import check_outcome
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
    check_outcome(m, "T7", 4032, m["success_original"], p["policy"])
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
        d.need(task == "T7", "wrong task")
        return first_trigger(x["diagnostics"][:limit], [json.loads(v) for v in x["fixture_context"][:limit]], grid_guard)

    with np.load(CHILD/"execution.npz", allow_pickle=False) as x, np.load(PARENT/"execution.npz", allow_pickle=False) as q:
        result = verify_arrays(m, p, x, q, first)
        d.need(result["error"] == 0.0, "not an exact state replay")
        if m["success_original"]:
            d.need({"bowl:carry", "bowl:place", "bowl:release"}.issubset(set(x["stages"]))
                   and not any("t7_bowl_guard_abort" in s for s in x["stages"]), "successful staged plan not proven")
        d.need(all(c["opened"] and abs(c["progress"] - r["first_measured_guard"]["latest_open_drawer_m"]) <= .006
                       for c in [json.loads(v) for v in x["fixture_context"]][m["prefix_actions"]:]), "drawer not preserved")
        contexts = [json.loads(v) for v in x["fixture_context"]]
        cut = m["prefix_actions"]
        if m["success_original"]:
            from recovery import held_ok
            d.need(any(c.get("deposit_geometry_ok") is True for c in contexts[cut:]), "actual deposit geometry not observed")
            start_bowl = np.asarray(contexts[cut]["bowl"])
            d.need(any(held_ok(h[1:4], np.asarray(c["bowl"]), start_bowl)
                       for h, c in zip(x["diagnostics"][cut:], contexts[cut:])), "actual lift not observed")
        d.need(all(np.isfinite(c.get("upright_cos", np.nan)) and c["upright_cos"] >= np.cos(np.deg2rad(5))
                   for c in contexts[cut-8:cut+1]), "unproven live upright entry")
        validate_saved_dataset(CHILD/"dataset", x["states"], x["actions"], SHAPES)
    with np.load(CHILD/"terminal_observation.npz", allow_pickle=False) as z:
        validate_observation(z["state"], z, SHAPES)
    [physical] = read_dataset(CHILD/"dataset")
    d.need(physical["numeric_sha256"] == result["numeric_sha256"] and physical["instruction"] == m["instruction"]
           and physical["row_count"] == m["executed_actions"], "different saved training observations/actions")
    files = {str(path.relative_to(CHILD)): d.sha(path) for path in sorted(CHILD.rglob("*")) if path.is_file()}
    save_new(AUDIT, dict(kind="latest-t7-bowl-physical-audit-retry-v2", task="T7", seed=4032, family="T7:4032",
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
        d.need(not OUTPUT.exists() and not STARTED.exists(), "trial already consumed")
        _, registration = binding()
        save_new(REG, dict(registration, registered_unix_ns=time.time_ns()))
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
