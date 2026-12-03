"""Immutable, restart-safe evaluator for a legitimately trained second RECAP candidate.

This module deliberately does not start work until `task --execute` is requested.
It never chooses seeds from scores and it never writes a promotion/public result: public
collection remains unavailable until `verify-confirmation` emits `public-ready.json`.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TASKS = [f"T{i}" for i in range(1, 11)]
DEV_SEEDS = tuple(range(9360, 9364))
CONFIRM_SEEDS = tuple(range(9500, 9520))
HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
E = ROUND.parent
HELPER = E / "code" / "evaluate_iteration.py"
HORIZONS = E / "fixtures" / "eval_horizons.json"
PUBLIC_SEEDS = E.parent.parent / "workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer/vla_lab/eval_seeds"


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


def dump_once_same(path, value):
    """Idempotent reporting never overwrites a prior, different scientific claim."""
    path = Path(path)
    if path.exists():
        need(load(path) == value, f"existing immutable receipt differs: {path}")
        return
    dump_new(path, value)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def helper():
    spec = importlib.util.spec_from_file_location("round2_eval_helper", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iter_seed_values(value, key=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from iter_seed_values(v, str(k).lower())
    elif isinstance(value, list):
        for v in value:
            yield from iter_seed_values(v, key)
    elif isinstance(value, int) and "seed" in key:
        yield value


def registered_seeds():
    """Conservative registry scan: any JSON field named like *seed* reserves its ints."""
    used = set()
    related = [E] + [d for d in sorted(E.parent.iterdir())
        if d.is_dir() and d != E and d.name.lower().startswith(("task-387-", "task-388-", "task-389-"))]
    for root in related:
        for path in root.rglob("*.json"):
            # This evaluator's own fixed registration is not historical evidence.
            if ROUND in path.parents:
                continue
            try:
                doc = load(path)
            except (OSError, json.JSONDecodeError):
                continue
            used.update(iter_seed_values(doc))
    return used


def policy_record(path):
    return helper().policy(path)


def artifact_tree(path):
    """Hash completed simulator output, excluding its self-referential receipt."""
    rows = []
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.name != "receipt.json":
            rows.append((str(file.relative_to(path)), sha(file)))
    need(rows, f"missing simulator artifacts: {path}")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def seed_doc(task, values):
    return {"kind": "recap-round2-fixed-seeds-v1", "task": task, "seeds": list(values)}


def seed_map(folder, count):
    out = {}
    for task in TASKS:
        doc = load(Path(folder) / f"{task}.json")
        need(doc == seed_doc(task, DEV_SEEDS if count == 4 else CONFIRM_SEEDS), f"changed {count}-episode seed fixture {task}")
        out[task] = doc["seeds"]
    return out


def attestation(path, candidate):
    path = Path(path).resolve()
    doc = load(path)
    required = {"kind", "candidate_sha256", "candidate_tree_sha256", "verified", "all_train_only", "source_registry", "source_registry_sha256"}
    need(required <= set(doc), "candidate lineage attestation incomplete")
    need(doc["kind"] == "recap-round2-candidate-lineage-v1" and doc["verified"] is True and doc["all_train_only"] is True, "candidate lineage not verified/train-only")
    source = Path(doc["source_registry"]).resolve()
    need(source.is_file() and sha(source) == doc["source_registry_sha256"], "candidate source registry drift")
    actual = policy_record(candidate)
    need(actual["model_sha256"] == doc["candidate_sha256"] and actual["tree_sha256"] == doc["candidate_tree_sha256"], "candidate differs from verified lineage")
    return {"path": str(path), "sha256": sha(path), "record": doc}


def assert_fresh_root():
    for name in ("plan.json", "development", "confirmation", "public-ready.json", "public"):
        need(not (ROUND / name).exists(), f"refuse overwrite/restart after {name}; audit existing immutable round")


def write_seed_fixtures():
    for phase, values in (("development-seeds", DEV_SEEDS), ("confirmation-seeds", CONFIRM_SEEDS)):
        folder = ROUND / phase
        for task in TASKS:
            dump_once_same(folder / f"{task}.json", seed_doc(task, values))


def predeclare(candidate, r1, b0, lineage):
    assert_fresh_root()
    used = registered_seeds()
    proposed = set(DEV_SEEDS) | set(CONFIRM_SEEDS)
    need(not (proposed & used), f"proposed round2 seed collision: {sorted(proposed & used)}")
    cand = policy_record(candidate)
    lin = attestation(lineage, candidate)
    rr1, bb0 = policy_record(r1), policy_record(b0)
    h = load(HORIZONS)
    need(set(h) == set(TASKS) and all(type(h[t]) is int and h[t] > 0 for t in TASKS), "invalid frozen horizon fixture")
    pub = helper().seeds(PUBLIC_SEEDS)
    need(all(pub[t] == list(range(100000, 100050)) for t in TASKS), "canonical public seeds")
    write_seed_fixtures()
    path = ROUND / "preregistration.json"
    created = load(path)["created_unix_ns"] if path.is_file() else time.time_ns()
    doc = {
        "kind": "recap-round2-preregistration-v1",
        "created_unix_ns": created,
        "evaluator_sha256": sha(Path(__file__)),
        "helper_sha256": sha(HELPER),
        "horizons_path": str(HORIZONS.resolve()), "horizons_sha256": sha(HORIZONS),
        "fixed_control": {"fps": 15, "chunk_size": 50, "n_action_steps": 50, "success_rule": "success_original", "no_video": True},
        "tasks": TASKS,
        "development": {"seed_dir": str((ROUND / "development-seeds").resolve()), "episodes_per_task": 4, "seeds": seed_map(ROUND / "development-seeds", 4)},
        "confirmation": {"seed_dir": str((ROUND / "confirmation-seeds").resolve()), "episodes_per_task": 20, "seeds": seed_map(ROUND / "confirmation-seeds", 20)},
        "public": {"seed_dir": str(PUBLIC_SEEDS.resolve()), "episodes_per_task": 50, "prohibited_before_confirmation": True, "canonical_total": 500},
        "policies": {"candidate": cand, "R1": rr1, "B0": bb0},
        "candidate_lineage": lin,
        "confirmation_rule": {"candidate_vs_R1_pp_min": 5.0, "candidate_vs_R1_paired_lower_pp_gt": 0.0, "candidate_vs_B0_pp_min": 0.0, "candidate_vs_B0_paired_lower_pp_gt": -5.0, "bootstrap_replicates": 10000, "bootstrap_seed": 1000},
        "no_adaptive_seed_selection": True,
    }
    doc = json.loads(json.dumps(doc))  # Normalize policy manifest tuples before immutable comparisons.
    dump_once_same(path, doc)
    dump_new(ROUND / "plan.json", {"kind": "recap-round2-plan-v1", "preregistration_sha256": sha(ROUND / "preregistration.json"), "policies": doc["policies"], "candidate_lineage_sha256": lin["sha256"], "phases": {k: doc[k] for k in ("development", "confirmation", "public")}})
    return doc


def plan():
    p = load(ROUND / "plan.json")
    need(p["preregistration_sha256"] == sha(ROUND / "preregistration.json"), "preregistration changed")
    r = load(ROUND / "preregistration.json")
    need(r["evaluator_sha256"] == sha(Path(__file__)) and r["helper_sha256"] == sha(HELPER) and r["horizons_sha256"] == sha(HORIZONS), "evaluator/helper/fixture drift")
    for name, expected in p["policies"].items():
        got = policy_record(expected["path"])
        need(got["model_sha256"] == expected["model_sha256"] and got["tree_sha256"] == expected["tree_sha256"], f"policy drift: {name}")
    lin = attestation(r["candidate_lineage"]["path"], p["policies"]["candidate"]["path"])
    need(lin["sha256"] == p["candidate_lineage_sha256"], "lineage attestation drift")
    for key, count in (("development", 4), ("confirmation", 20)):
        need(seed_map(r[key]["seed_dir"], count) == r[key]["seeds"], f"{key} seed fixture drift")
    public = helper().seeds(r["public"]["seed_dir"])
    need(all(public[t] == list(range(100000, 100050)) for t in TASKS), "canonical public seed fixture drift")
    return r, p


def phase_seeds(registration, phase):
    if phase == "public":
        return helper().seeds(registration[phase]["seed_dir"])
    return registration[phase]["seeds"]


def task_command(phase, name, task, execute=False, runner=None, workdir=None):
    r, p = plan()
    need(phase in ("development", "confirmation", "public") and name in p["policies"] and task in TASKS, "invalid evaluation task")
    if phase == "confirmation":
        need((ROUND / "development-pass.json").is_file(), "confirmation requires immutable development pass")
    if phase == "public":
        need(name == "candidate" and (ROUND / "public-ready.json").is_file(), "public requires immutable passing confirmation")
    out = ROUND / phase / name / task
    need(not out.exists(), f"refuse existing or partial output: {out}")
    spec = r[phase]
    seeds = phase_seeds(r, phase)[task]
    command = ["./run_python.sh", "vla_lab/scripts/eval_smolvla.py", "--task", task, "--seeds-dir", spec["seed_dir"], "--episodes", str(len(seeds)), "--policy-path", p["policies"][name]["path"], "--output", str((ROUND / phase / name).resolve()), "--horizons", str(HORIZONS.resolve()), "--n-action-steps", "50", "--no-video", "--device", "cuda:0"]
    receipt = {"kind": "recap-round2-task-receipt-v1", "created_unix_ns": time.time_ns(), "phase": phase, "policy": p["policies"][name], "task": task, "seeds": seeds, "horizon": load(HORIZONS)[task], "fixed_control": r["fixed_control"], "command": command, "completed": False}
    if not execute:
        return {"label": f"eval-round2-{phase}-{name}-{task}", "kind": "sim", "command": command, "receipt": receipt}
    need(runner is not None, "--execute requires locked metered runner")
    runner = Path(runner).resolve()
    text = runner.read_text()
    required_runner = ("meter_human_study.py", "flock -x 8", "registration.sha256", "evaluation-fixtures.sha256", "scene-fixtures.sha256", "device_peak_mib<=15000")
    need(runner.is_file() and all(token in text for token in required_runner), "runner is not locked/metered/fixture-verified")
    out.mkdir(parents=True)
    dump_new(out / "receipt.json", receipt)
    run = subprocess.run([str(runner), f"eval-round2-{phase}-{name}-{task}", "sim", *command], cwd=str(Path(workdir).resolve()) if workdir else None)
    complete = run.returncode == 0
    receipt["completed"] = complete
    receipt["completed_unix_ns"] = time.time_ns()
    if complete:
        # Hardened legacy audit validates trace shapes, ordered seeds, success and horizon.
        helper().audit_task(out, task, seeds, p["policies"][name], receipt["horizon"], receipt_required=False)
        receipt["artifact_tree_sha256"] = artifact_tree(out)
        receipt["summary_sha256"] = sha(out / "summary.json")
        receipt["episodes_sha256"] = sha(out / "episodes.json")
        meter = runner.parent / "logs" / f"eval-round2-{phase}-{name}-{task}-usage.json"
        meter_command = runner.parent / "logs" / f"eval-round2-{phase}-{name}-{task}-command.txt"
        need(meter.is_file() and meter_command.is_file(), "missing runner meter/command receipt")
        usage = load(meter)
        need(usage.get("exit_code") == 0 and usage.get("error") is None and usage.get("samples", 0) > 0 and usage.get("device_peak_mib", 15001) <= 15000, "meter receipt rejected run")
        receipt["meter"] = {"path": str(meter.resolve()), "sha256": sha(meter), "samples": usage["samples"], "device_peak_mib": usage["device_peak_mib"], "command_path": str(meter_command.resolve()), "command_sha256": sha(meter_command)}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if not complete:
        raise RuntimeError(f"metered runner exited {run.returncode}")
    return receipt


def audit_round_task(phase, name, task, r, p):
    """Re-read both evaluator traces and our meter/hash-bound task receipt."""
    folder = ROUND / phase / name / task
    receipt = load(folder / "receipt.json")
    seeds = phase_seeds(r, phase)[task]
    need(receipt.get("kind") == "recap-round2-task-receipt-v1" and receipt.get("completed") is True, "task receipt incomplete")
    need(receipt.get("phase") == phase and receipt.get("policy") == p["policies"][name] and receipt.get("task") == task and receipt.get("seeds") == seeds and receipt.get("horizon") == load(HORIZONS)[task], "task receipt binding drift")
    need(receipt.get("fixed_control") == r["fixed_control"], "control contract drift")
    helper().audit_task(folder, task, seeds, p["policies"][name], receipt["horizon"], receipt_required=False)
    need(receipt.get("artifact_tree_sha256") == artifact_tree(folder), "simulator artifact tree changed")
    need(receipt.get("summary_sha256") == sha(folder / "summary.json") and receipt.get("episodes_sha256") == sha(folder / "episodes.json"), "summary/episodes hash changed")
    meter = receipt.get("meter", {})
    meter_path, command_path = Path(meter.get("path", "")), Path(meter.get("command_path", ""))
    need(meter_path.is_file() and command_path.is_file() and meter.get("sha256") == sha(meter_path) and meter.get("command_sha256") == sha(command_path), "meter/command receipt drift")
    usage = load(meter_path)
    need(usage.get("exit_code") == 0 and usage.get("error") is None and usage.get("samples", 0) > 0 and usage.get("device_peak_mib", 15001) <= 15000, "meter evidence rejected")
    return helper().audit_task(folder, task, seeds, p["policies"][name], receipt["horizon"], receipt_required=False)


def scores(phase, name, r, p):
    values = []
    for task in TASKS:
        values.append(audit_round_task(phase, name, task, r, p))
    # Re-read rows to preserve seed pairing, not just task totals.
    matrix = []
    for task in TASKS:
        rows = load(ROUND / phase / name / task / "episodes.json")
        matrix.append([float(x["success"]) for x in rows])
    return np.asarray(matrix), int(sum(values))


def paired(candidate, baseline):
    diff = candidate - baseline
    rng = np.random.default_rng(1000)
    samples = np.array([diff[np.arange(diff.shape[0])[:, None], rng.integers(diff.shape[1], size=diff.shape)].mean() for _ in range(10000)])
    return 100 * float(diff.mean()), 100 * float(np.quantile(samples, .025))


def verify_development():
    r, p = plan()
    totals = {name: scores("development", name, r, p)[1] for name in ("candidate", "R1", "B0")}
    passed = totals["candidate"] > totals["R1"] and totals["candidate"] >= totals["B0"]
    doc = {"kind": "recap-round2-development-report-v1", "plan_sha256": sha(ROUND / "plan.json"), "totals": totals, "criterion_passed": passed, "selection_only": True, "no_confirmation_or_public_claim": True}
    dump_once_same(ROUND / "development-report.json", doc)
    if passed:
        dump_once_same(ROUND / "development-pass.json", {"kind": "recap-round2-development-pass-v1", "report_sha256": sha(ROUND / "development-report.json"), "candidate_sha256": p["policies"]["candidate"]["model_sha256"]})
    return doc


def verify_confirmation():
    r, p = plan()
    dev = load(ROUND / "development-pass.json")
    need(dev["report_sha256"] == sha(ROUND / "development-report.json"), "development pass/report mismatch")
    matrices = {name: scores("confirmation", name, r, p)[0] for name in ("candidate", "R1", "B0")}
    r1 = list(paired(matrices["candidate"], matrices["R1"]))
    b0 = list(paired(matrices["candidate"], matrices["B0"]))
    passed = r1[0] >= 4.999999 and r1[1] > 0 and b0[0] >= 0 and b0[1] > -5
    path = ROUND / "confirmation-report.json"
    if (ROUND / "public").exists():
        need(path.is_file() and (ROUND / "public-ready.json").is_file(),
             "public started before sealed confirmation/readiness")
    doc = {"kind": "recap-round2-confirmation-report-v1", "plan_sha256": sha(ROUND / "plan.json"), "candidate_vs_R1_pp": r1, "candidate_vs_B0_pp": b0, "passed": passed, "criteria": r["confirmation_rule"], "public_not_run_at_confirmation": True}
    dump_once_same(path, doc)
    if passed:
        dump_once_same(ROUND / "public-ready.json", {"kind": "recap-round2-public-ready-v1", "confirmation_report_sha256": sha(ROUND / "confirmation-report.json"), "candidate_sha256": p["policies"]["candidate"]["model_sha256"], "canonical_public_episodes": 500, "seeds_dir": r["public"]["seed_dir"]})
    return doc


def verify_public():
    """Audit all canonical 500 outputs; deliberately makes no promotion claim."""
    r, p = plan()
    ready = load(ROUND / "public-ready.json")
    need(ready["confirmation_report_sha256"] == sha(ROUND / "confirmation-report.json"), "public readiness/report drift")
    matrix, total = scores("public", "candidate", r, p)
    need(matrix.shape == (10, 50) and total == int(matrix.sum()), "incomplete public matrix")
    doc = {"kind": "recap-round2-public-audit-v1", "plan_sha256": sha(ROUND / "plan.json"), "candidate_sha256": p["policies"]["candidate"]["model_sha256"], "canonical_episodes": 500, "successes": total, "no_promotion_claim": True}
    dump_once_same(ROUND / "public-audit.json", doc)
    return doc


def terminal_failure(phase, category, detail):
    """Status-monitorable, immutable terminal outcome; never writes a promotion result."""
    name = f"{category}-failure-{phase}.json"
    plan_path = ROUND / "plan.json"
    doc = {"kind": "recap-round2-terminal-failure-v1", "phase": phase, "category": category,
           "plan_sha256": sha(plan_path) if plan_path.is_file() else None, "detail": detail,
           "no_public_promotion_claim": True}
    dump_once_same(ROUND / name, doc)
    return {"exit_code": 10 if category == "scientific" else 20, "failure": name, **doc}


def run_phase(phase, names, r, p, runner, workdir):
    for name in names:
        for task in TASKS:
            output = ROUND / phase / name / task
            if output.exists():
                audit_round_task(phase, name, task, r, p)
            else:
                task_command(phase, name, task, execute=True, runner=runner, workdir=workdir)
                audit_round_task(phase, name, task, r, p)


def run(runner, workdir):
    """The only execution driver: 30 development -> 30 confirmation -> 10 public."""
    phase = "development"
    try:
        r, p = plan()
        run_phase(phase, ("candidate", "R1", "B0"), r, p, runner, workdir)
        development = verify_development()
        if not development["criterion_passed"]:
            return terminal_failure(phase, "scientific", development)
        phase = "confirmation"
        run_phase(phase, ("candidate", "R1", "B0"), r, p, runner, workdir)
        confirmation = verify_confirmation()
        if not confirmation["passed"]:
            return terminal_failure(phase, "scientific", confirmation)
        phase = "public"
        run_phase(phase, ("candidate",), r, p, runner, workdir)
        public = verify_public()
        completion = {"kind": "recap-round2-evaluation-completion-v1", "plan_sha256": sha(ROUND / "plan.json"),
                      "public_audit_sha256": sha(ROUND / "public-audit.json"), "public_successes": public["successes"],
                      "no_promotion_claim": True}
        dump_once_same(ROUND / "completion.json", completion)
        return {"exit_code": 0, "completion": completion}
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return terminal_failure(phase, "operational", {"error": str(exc)})


def verify_result():
    """Read-only completion/failure audit for a monitor or root verifier."""
    r, p = plan()
    completions = []
    for path in sorted(ROUND.glob("*-failure-*.json")):
        doc = load(path)
        need(doc.get("kind") == "recap-round2-terminal-failure-v1" and doc.get("plan_sha256") == sha(ROUND / "plan.json"), f"invalid terminal failure: {path}")
        completions.append({"status": doc["category"], "path": str(path), "phase": doc["phase"]})
    if (ROUND / "completion.json").is_file():
        need(all((ROUND / name).is_file() for name in ("development-report.json", "development-pass.json",
             "confirmation-report.json", "public-ready.json", "public-audit.json")),
             "incomplete previously sealed comparison")
        need(verify_development()["criterion_passed"] and verify_confirmation()["passed"],
             "actual development or confirmation evidence no longer passes")
        public = verify_public()
        done = load(ROUND / "completion.json")
        need(done.get("kind") == "recap-round2-evaluation-completion-v1" and done.get("public_audit_sha256") == sha(ROUND / "public-audit.json") and done.get("public_successes") == public["successes"] and done.get("no_promotion_claim") is True, "completion evidence drift")
        completions.append({"status": "completed_no_promotion", "path": str(ROUND / "completion.json"), "public_successes": public["successes"]})
    need(len(completions) == 1, "require exactly one terminal round2 result")
    return completions[0]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="op", required=True)
    q = sub.add_parser("predeclare")
    q.add_argument("--candidate", required=True); q.add_argument("--r1", required=True); q.add_argument("--b0", required=True); q.add_argument("--lineage", required=True)
    q = sub.add_parser("task")
    q.add_argument("--phase", choices=("development", "confirmation", "public"), required=True); q.add_argument("--policy", choices=("candidate", "R1", "B0"), required=True); q.add_argument("--task", choices=TASKS, required=True); q.add_argument("--execute", action="store_true"); q.add_argument("--runner"); q.add_argument("--workdir")
    sub.add_parser("verify-development"); sub.add_parser("verify-confirmation"); sub.add_parser("verify-public"); sub.add_parser("verify-result"); sub.add_parser("show-plan")
    q = sub.add_parser("run"); q.add_argument("--runner", required=True); q.add_argument("--workdir", required=True)
    a = ap.parse_args()
    if a.op == "predeclare": result = predeclare(a.candidate, a.r1, a.b0, a.lineage)
    elif a.op == "task": result = task_command(a.phase, a.policy, a.task, a.execute, a.runner, a.workdir)
    elif a.op == "verify-development": result = verify_development()
    elif a.op == "verify-confirmation": result = verify_confirmation()
    elif a.op == "verify-public": result = verify_public()
    elif a.op == "verify-result": result = verify_result()
    elif a.op == "run":
        result = run(a.runner, a.workdir)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        raise SystemExit(result["exit_code"])
    else: result = plan()[1]
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print("NOT_VERIFIED:", exc, file=sys.stderr)
        raise SystemExit(2)
