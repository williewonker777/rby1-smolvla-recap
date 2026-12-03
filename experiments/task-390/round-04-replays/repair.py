"""One baseline physical intervention per failed member of the sealed R5 TRAIN cohort.

This adapter changes only provenance/dispatch, not the registered collectors,
failure predicates, simulator, action clock, success rule, or teacher plans.
Nothing imports Isaac or executes a simulator unless ``collect`` is explicit
and has the live stage-runner/meter/lock ancestry recorded in its intent.
"""
import argparse
from datetime import datetime
import json
import hashlib
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import clock_t1


HERE = Path(__file__).resolve().parent
E = HERE.parent
ACQUISITION = E / "round-04-acquisition"
PRIOR_SOURCE = E / "round-03-repairs/repair.py"
PRIOR_SHA = "3f2d267a3163742b92d68bf34ff983b7839c32ad43db290c7e9b1a7cf11d5424"
ACQUIRE_SHA = "2c0fb48faa780340c2f4ecb75d17fddefb8613aeb2dceac598c570a33e119534"


def read_module(path, name, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("immutable source drift: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load the old adapter in its own unchanged namespace first. Its pure physical
# verifier and collector composition keep all old controller globals intact.
prior = read_module(PRIOR_SOURCE, "round04_unchanged_physical_verifier", PRIOR_SHA)
acquisition = read_module(ACQUISITION / "acquire.py", "round04_r5_acquisition", ACQUIRE_SHA)
baseline = prior.baseline
load, need, save_new, sha = prior.load, prior.need, prior.save_new, prior.sha
make_collector = prior.make_collector
first_trigger = prior.first_trigger
physical_record = prior.physical_record
disposition = prior.disposition

TASKS = acquisition.TASKS
SEEDS = acquisition.SEEDS
REG = HERE / "replay-scope.json"
COHORT = ACQUISITION / "full-train-cohort.json"
OUTPUT = HERE / "repairs"
INDEX = HERE / "repair-index.json"
P = acquisition.P
COLLECTORS = baseline.COLLECTORS
RECIPE = baseline.RECIPE


def cohort_rows():
    c = load(COHORT)
    need(c["kind"] == "sealed-next-recap-train-cohort-v1"
         and c["rollouts_complete"] is True and c["has_scripted_interventions"] is False
         and c["eligible_for_policy_evaluation"] is False
         and c["registration_sha256"] == sha(acquisition.REG)
         and c["calibration_cohort"] == {t: list(SEEDS) for t in TASKS},
         "requires the entire sealed R5 TRAIN cohort")
    rows = {(r["task"], r["seed"]): r for r in c["episodes"]}
    need(len(rows) == len(c["episodes"]) == 50
         and set(rows) == {(t, s) for t in TASKS for s in SEEDS}
         and all(type(r["original_success"]) is bool and r["split"] == "train" for r in rows.values()),
         "wrong or incomplete TRAIN cohort")
    return rows


def acquisition_evidence():
    """Independent reread; no calls which create acquisition artifacts."""
    rows = cohort_rows()  # Fail before expensive inspection while collection is live.
    doc = acquisition.verify()
    rebuilt = []
    receipts = {}
    for task in TASKS:
        path = ACQUISITION / "receipts" / f"{task}.json"
        saved = load(path)
        expected = {"kind": "round04-sealed-train-task-v1", "registration_sha256": sha(acquisition.REG),
                    "task": task, "meter": acquisition.meter_evidence(task, doc),
                    "episodes": acquisition.inspect_task(task, doc)}
        need(saved == expected, "acquisition receipt differs from real physical output")
        rebuilt.extend(expected["episodes"])
        receipts[str(path)] = sha(path)
    need(rebuilt == load(COHORT)["episodes"], "cohort differs from all metered TRAIN outputs")
    return doc, rows, receipts


def source_hashes():
    need(sha(PRIOR_SOURCE) == PRIOR_SHA and sha(Path(acquisition.__file__)) == ACQUIRE_SHA,
         "immutable physical verifier/acquisition source drift")
    paths = [Path(__file__), HERE / "run.bash", HERE / "test_repair.py", PRIOR_SOURCE,
             Path(acquisition.__file__), Path(baseline.__file__),
             E / "runstage.bash", E / "followup/code/qualify_repair.py",
             E / "code/train-lib/iter_recap_fixture_repair.py", P / "vla_lab/scripts/oracle.py"]
    paths.extend(COLLECTORS.values())
    paths.extend(Path(p) for p in clock_t1.bindings()["source_sha256"])
    paths.append(HERE/"test_clock_route.py")
    # Acquisition already pins the original simulator, predicates, scene and
    # normalization inputs; include them, not just the immediate adapter files.
    sources = acquisition.source_hashes()
    sources.update({str(p.resolve()): sha(p) for p in paths})
    return sources


def decisions(rows):
    return [{"task": t, "seed": s, "original_success": rows[t, s]["original_success"],
             "run_teacher": not rows[t, s]["original_success"], "recipe": RECIPE[t],
             "entry_route": clock_t1.ROUTE if (t, s) == clock_t1.KEY else "stock_first_trigger"}
            for t in TASKS for s in SEEDS]


def register():
    need(not any(p.exists() for p in (REG, OUTPUT, HERE / "intents", HERE / "started", HERE / "audits", INDEX)),
         "registration requires a fresh repair lane")
    doc, rows, receipts = acquisition_evidence()
    need(rows[clock_t1.KEY]["original_success"] is False, "native route requires the actual fixed original failure")
    registration = {"kind": "round04-r5-baseline-physical-repairs-v1",
                    "registered_unix_ns": time.time_ns(), "cohort_sha256": sha(COHORT),
                    "acquisition_registration_sha256": sha(acquisition.REG),
                    "acquisition_receipts_sha256": receipts, "behavior_policy": doc["behavior_policy"],
                    "model_sha256": acquisition.MODEL_SHA, "source_sha256": source_hashes(),
                    "output": str(OUTPUT), "decisions": decisions(rows),
                    "max_replays_per_failed_parent": 1, "no_reset_after_takeover": True,
                    "baseline_recipes_unchanged": True, "evaluation_use": False,
                    "native_clock_replacement": clock_t1.bindings(),
                    "human_control": False, "source": "scripted_recovery"}
    need(not acquisition.official_active(), "R5 evaluator resumed before replay registration")
    save_new(REG, registration)
    return registration


def read_rules():
    r = load(REG)
    need(acquisition.rejection_gate() == load(acquisition.REG)["rejection"],
         "inactive independently verified R5 rejection drift")
    need(r["kind"] == "round04-r5-baseline-physical-repairs-v1"
         and r["model_sha256"] == acquisition.MODEL_SHA
         and r["cohort_sha256"] == sha(COHORT)
         and r["acquisition_registration_sha256"] == sha(acquisition.REG)
         and r["behavior_policy"] == load(acquisition.REG)["behavior_policy"]
         and r["output"] == str(OUTPUT) and r["source_sha256"] == source_hashes()
         and r["max_replays_per_failed_parent"] == 1 and r["no_reset_after_takeover"] is True
         and r["baseline_recipes_unchanged"] is True and r["evaluation_use"] is False
         and r["native_clock_replacement"] == clock_t1.bindings()
         and r["human_control"] is False and r["source"] == "scripted_recovery",
         "repair registration or immutable input drift")
    expected = {str(ACQUISITION / "receipts" / f"{t}.json") for t in TASKS}
    need(set(r["acquisition_receipts_sha256"]) == expected
         and all(sha(Path(p)) == h for p, h in r["acquisition_receipts_sha256"].items()),
         "acquisition receipt drift")
    rows = cohort_rows()
    need(r["decisions"] == decisions(rows), "repair decisions changed")
    return r, rows


def parent_for(r, rows, task, seed):
    need((task, seed) in rows, "unregistered TRAIN parent")
    row = rows[task, seed]
    root = acquisition.OUTPUT / "train" / task / f"seed-{seed}"
    need(row["original_success"] is False and Path(row["episode_dir"]) == root
         and row["behavior_policy_sha256"] == r["behavior_policy"]["sha256"]
         and not root.with_name(root.name + ".pending").exists()
         and not (root / "error.json").exists(), "requires the actual failed R5 TRAIN parent")
    for name, field in (("manifest.json", "manifest_sha256"), ("execution.npz", "execution_sha256"),
                        ("terminal_observation.npz", "terminal_sha256")):
        need(sha(root / name) == row[field], "parent artifact drift")
    need(acquisition.artifact_tree(root) == row["artifact_tree_sha256"], "parent video/dataset tree changed")
    m = load(root / "manifest.json")
    baseline.check_outcome(m, task, seed, False, r["behavior_policy"])
    need(m["action_source"] == "autonomous_policy" and m["train_eligible"] is True
         and m["executed_actions"] == row["actions"], "not an autonomous failed TRAIN trajectory")
    return root, m


def label(task, seed):
    need(task in TASKS and type(seed) is int and seed in SEEDS, "unregistered TRAIN key")
    return f"repair-r04-{task}-{seed}"


def command(task, seed):
    label(task, seed)
    return ["./run_python.sh", str(Path(__file__)), "collect", "--task", task, "--seed", str(seed),
            "--parent", str(acquisition.OUTPUT / "train" / task / f"seed-{seed}"), "--output", str(OUTPUT)]


def record_path(kind, task, seed):
    label(task, seed)
    return HERE / kind / f"{task}-{seed}.json"


def meter_paths(task, seed):
    prefix = E / "logs" / label(task, seed)
    return Path(str(prefix) + "-command.txt"), Path(str(prefix) + "-usage.json")


def intent_for(task, seed, r):
    intent = load(record_path("intents", task, seed))
    need(intent["task"] == task and intent["seed"] == seed and intent["command"] == command(task, seed)
         and intent["label"] == label(task, seed) and intent["registration_sha256"] == sha(REG)
         and intent["created_unix_ns"] >= r["registered_unix_ns"], "execution intent drift")
    return intent


def require_live_meter(task, seed, r):
    intent = intent_for(task, seed, r)
    cmd, meter = meter_paths(task, seed)
    need(cmd.is_file() and shlex.split(cmd.read_text()) == ["sim", *command(task, seed)]
         and not meter.exists(), "requires a fresh registered stage command")
    runstage_pids, ancestors = [], []
    pid = os.getppid()
    while pid > 1:
        proc = Path("/proc") / str(pid)
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        ancestors.append(argv)
        if str(E / "runstage.bash").encode() in argv and label(task, seed).encode() in argv:
            runstage_pids.append(pid)
        pid = int(next(line.split()[1] for line in (proc / "status").read_text().splitlines()
                       if line.startswith("PPid:")))
    prefix = str(E / "logs" / label(task, seed)).encode()
    need(runstage_pids and any(b"vla_lab/scripts/meter_human_study.py" in a and prefix in a for a in ancestors),
         "missing live registered runstage/meter ancestors")
    lock = acquisition.W / "human-correction-study/locks/simulator.lock"
    need(any((Path("/proc") / str(pid) / "fd/8").resolve() == lock.resolve() for pid in runstage_pids),
         "missing runstage-owned simulator lock")
    return intent, cmd



def collect(task, seed, parent, output):
    r, rows = read_rules()
    actual, original = parent_for(r, rows, task, seed)
    child = OUTPUT / "train" / task / f"seed-{seed}"
    need(parent.resolve() == actual and output.resolve() == OUTPUT
         and not child.exists() and not child.with_name(child.name + ".pending").exists()
         and not record_path("started", task, seed).exists(), "wrong destination or already consumed physical trial")
    _, cmd = require_live_meter(task, seed, r)
    save_new(record_path("started", task, seed), {"registration_sha256": sha(REG),
             "intent_sha256": sha(record_path("intents", task, seed)), "command_sha256": sha(cmd),
             "started_unix_ns": time.time_ns(), "parent_manifest_sha256": sha(actual / "manifest.json")})
    main = clock_t1.compose(actual, original, r["native_clock_replacement"]) if (task, seed) == clock_t1.KEY else make_collector(task, original, actual)
    sys.argv = [str(COLLECTORS[RECIPE[task][0]]), "--parent", str(actual), "--output", str(OUTPUT)]
    main.main()


def meter_evidence(task, seed, r):
    intent = intent_for(task, seed, r)
    started = load(record_path("started", task, seed))
    cmd, meter = meter_paths(task, seed)
    usage = load(meter)
    need(started["registration_sha256"] == sha(REG)
         and started["intent_sha256"] == sha(record_path("intents", task, seed))
         and started["command_sha256"] == sha(cmd)
         and shlex.split(cmd.read_text()) == ["sim", *command(task, seed)]
         and usage["command"] == command(task, seed) and usage["exit_code"] == 0
         and usage["error"] is None and usage["samples"] > 0 and 0 < usage["device_peak_mib"] <= 15000,
         "missing, different, excessive, or incomplete metered repair")
    ns = int(datetime.fromisoformat(usage["started"]).timestamp() * 1e9)
    need(intent["created_unix_ns"] <= ns <= started["started_unix_ns"] <= meter.stat().st_mtime_ns,
         "physical trial chronology drift")
    return {"meter_sha256": sha(meter), "command_sha256": sha(cmd),
            "started_sha256": sha(record_path("started", task, seed)),
            "intent_sha256": sha(record_path("intents", task, seed))}, started



def audit_physical(child, parent, pm, task, seed, registered):
    if (task, seed) == clock_t1.KEY:
        return clock_t1.validate_outcome(prior, child, parent, pm, registered["behavior_policy"],
                                         registered["native_clock_replacement"])
    return physical_record(child, parent, pm, task, seed, registered["behavior_policy"])


def audit(task, seed):
    r, rows = read_rules()
    parent, pm = parent_for(r, rows, task, seed)
    meter, started = meter_evidence(task, seed, r)
    child = OUTPUT / "train" / task / f"seed-{seed}"
    need(started["parent_manifest_sha256"] == sha(parent / "manifest.json")
         and (child / "manifest.json").stat().st_mtime_ns >= started["started_unix_ns"],
         "child predates registered physical trial")
    proof = audit_physical(child, parent, pm, task, seed, r)
    row = {"kind": "round04-r5-baseline-physical-audit-v1", "registration_sha256": sha(REG),
           "repair_registration_sha256": sha(REG), "meter": meter, **proof}
    acquisition.same_or_save(record_path("audits", task, seed), row)
    return row


def run(task, seed):
    r, rows = read_rules()
    parent_for(r, rows, task, seed)
    if record_path("audits", task, seed).exists():
        return audit(task, seed)
    child = OUTPUT / "train" / task / f"seed-{seed}"
    need(not any(p.exists() for p in (record_path("intents", task, seed), record_path("started", task, seed),
                                    child, child.with_name(child.name + ".pending")))
         and not list((E / "logs").glob(label(task, seed) + "*")),
         "partial/prior attempt: inspect; never auto-retry or overwrite")
    need(not acquisition.official_active(), "R5 evaluator resumed before physical intent")
    save_new(record_path("intents", task, seed), {"task": task, "seed": seed, "label": label(task, seed),
             "command": command(task, seed), "registration_sha256": sha(REG), "created_unix_ns": time.time_ns()})
    subprocess.run([str(E / "runstage.bash"), label(task, seed), "sim", *command(task, seed)], cwd=P, check=True)
    return audit(task, seed)


def finalize():
    r, rows = read_rules()
    records, seen = [], set()
    for decision in r["decisions"]:
        task, seed = decision["task"], decision["seed"]
        if not decision["run_teacher"]:
            child = OUTPUT / "train" / task / f"seed-{seed}"
            need(not any(p.exists() for p in (record_path("audits", task, seed), record_path("intents", task, seed),
                                            record_path("started", task, seed), child,
                                            child.with_name(child.name + ".pending"))), "teacher data for original success")
            continue
        need(record_path("audits", task, seed).is_file(), "not every failed TRAIN parent has an audited decision")
        row = audit(task, seed)
        if row["cut"] is not None:
            key = row["family"], row["target_signature"]
            need(key not in seen, "duplicate physical intervention")
            seen.add(key)
        records.append(row)
    wins = sum(r["actor_positive_eligible"] for r in records)
    index = {"kind": "round04-r5-baseline-physical-interventions-v1", "records": records,
             "valid_latest_behavior_rollouts": len(rows), "cohort_sha256": sha(COHORT),
             "latest_cohort_sha256": sha(COHORT), "latest_repair_registration_sha256": sha(REG),
             "repair_registration_sha256": sha(REG), "complete": True, "corrected_successes": wins,
             "failed_changed_teacher": sum(r["disposition"] == "critic_only" for r in records),
             "excluded_no_takeover": sum(r["disposition"] == "excluded_no_takeover" for r in records),
             "eligible_for_specialist": wins > 0, "evaluation_use": False, "no_training_started": True}
    acquisition.same_or_save(INDEX, index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for op in ("check-inputs", "check", "register", "verify", "finalize", "pending"):
        sub.add_parser(op)
    for op in ("run", "audit", "collect"):
        cmd = sub.add_parser(op)
        cmd.add_argument("--task", choices=TASKS, required=True)
        cmd.add_argument("--seed", type=int, choices=SEEDS, required=True)
        if op == "collect":
            cmd.add_argument("--parent", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.op == "check-inputs":
        source_hashes()
        print("INPUTS_ONLY: unchanged collectors and proven R5 sources; no cohort, registration, outcomes or simulator")
    elif args.op == "check":
        acquisition_evidence(); source_hashes()
        print("READY: complete TRAIN cohort and physical acquisition re-audited; no writes")
    elif args.op == "register":
        r = register(); print("REGISTERED", sha(REG), sum(d["run_teacher"] for d in r["decisions"]))
    elif args.op == "verify":
        read_rules(); print("VERIFIED", sha(REG))
    elif args.op == "pending":
        r, _ = read_rules()
        for d in r["decisions"]:
            if d["run_teacher"]:
                print(d["task"], d["seed"])
    elif args.op == "finalize":
        r = finalize(); print("COMPLETE_PHYSICAL_REPAIRS", r["corrected_successes"], r["failed_changed_teacher"],
                              r["excluded_no_takeover"], "NO_TRAINING_OR_PROMOTION")
    elif args.op == "collect":
        collect(args.task, args.seed, args.parent, args.output)
    else:
        row = run(args.task, args.seed) if args.op == "run" else audit(args.task, args.seed)
        print("PHYSICAL_REPAIR", row["task"], row["seed"], row["cut"], row["disposition"])


if __name__ == "__main__":
    main()
