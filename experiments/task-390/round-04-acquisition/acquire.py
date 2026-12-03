"""Fail-closed, 50-trial TRAIN acquisition from the scientifically rejected R5.

No simulator import or launch except the explicit ``run`` command. Registration
is immutable; partial physical output is never silently resumed or overwritten.
"""
import argparse
from datetime import datetime
import hashlib
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np


HERE = Path(__file__).resolve().parent
E = HERE.parent
N = E / "next-round"
V = E / "round-03-evaluation"
TRAIN = E / "round-03-training"
ACTOR = TRAIN / "actor-train-audit.json"
PRIOR = E / "round-03-acquisition/acquire.py"
CONTROL_REFERENCE = E / "round-03-acquisition/autonomous/train/T1/seed-4035/manifest.json"
EVALUATOR_SHA = "ff201701b49867e520bbe97af5eadaaedb0c9011ab68393ec1d3dab288667bd1"
ACTOR_SHA = "9f00173144cf170f2dd6786a98af3d2c3e6c9d35d681e4cb2cd4b59d10dba0e3"
PRIOR_SHA = "130457802563f33a094eb8229ef35abf0cb8c1bb1cfa091252210fb8de42c311"
LOCAL = E.parent.parent
W = LOCAL / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
MODEL = TRAIN / "actor-train-ready/deploy/pretrained_model"
OUTPUT = HERE / "autonomous"
REG = HERE / "registration.json"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4040, 4045))
MODEL_SHA = "3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf"
TREE_SHA = "9f4693a9c5864f35189af4a965560d1675c9892fc9734955a40169120e87eb86"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def same_or_save(path, value):
    if Path(path).exists():
        need(load(path) == value, f"sealed receipt changed: {path}")
    else:
        save(path, value)


def official_active():
    """Liveness only: never consult outcomes while any original evaluator is active."""
    lock = V / "evaluation.lock"
    if lock.exists():
        with lock.open("rb") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if str(V / "evaluate.py").encode() in args and (b"run" in args or b"task" in args):
            return True
        if any(arg.startswith(b"eval-round3-") for arg in args):
            return True
        if b"vla_lab/scripts/eval_smolvla.py" in args and any(str(V).encode() in arg for arg in args):
            return True
    return False


def evaluator_module():
    need(sha(V / "evaluate.py") == EVALUATOR_SHA, "frozen R5 evaluator changed")
    spec = importlib.util.spec_from_file_location("round04_rejected_r5", V / "evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def rejection_gate():
    need(not official_active(), "official R5 evaluator still active; no outcome access")
    ev = evaluator_module()
    result = ev.audit_result()  # Full independent all-arm physical reconstruction, not a flag.
    need(result["status"] == "scientific" and result["phase"] in ("development", "confirmation")
         and result["complete_evidence"] is False, "requires completed R5 scientific rejection")
    r, p = ev.plan()
    candidate = p["policies"]["candidate"]
    need(candidate["path"] == str(MODEL) and candidate["model_sha256"] == MODEL_SHA
         and candidate["tree_sha256"] == TREE_SHA, "wrong rejected candidate")
    phase = result["phase"]
    terminal = Path(result["path"])
    need(terminal.parent.resolve() == V.resolve() and result["terminal_sha256"] == sha(terminal),
         "unbound scientific terminal")
    report = V / (phase + "-report.json")
    detail = load(terminal)["detail"]
    flag = "criterion_passed" if phase == "development" else "passed"
    need(load(report) == detail and detail[flag] is False, "scientific report drift")
    phases = ("development",) if phase == "development" else ("development", "confirmation")
    receipts = {}
    trials = 0
    for ph in phases:
        for arm in ("candidate", "R1", "B0"):
            for task in TASKS:
                path = V / ph / arm / task / "receipt.json"
                row = load(path)
                usage = load(row["meter"]["path"])
                need(usage["command"] == row["command"], "evaluation meter command drift")
                need(row["seeds"] == r["phases"][ph]["seeds"][task], "evaluation seed drift")
                receipts[f"{ph}/{arm}/{task}"] = sha(path)
                trials += len(row["seeds"])
    need(trials == (120 if phase == "development" else 720), "incomplete rejection population")
    need(not official_active(), "evaluator resumed during verification")
    return {"phase": phase, "terminal": str(terminal), "terminal_sha256": sha(terminal),
            "report_sha256": sha(report), "plan_sha256": sha(V / "plan.json"),
            "audited_task_groups": len(receipts), "audited_trials": trials,
            "receipts_sha256": receipts}


def seed_ints(value, seed_key=False):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from seed_ints(child, seed_key or "seed" in key.lower())
    elif isinstance(value, list):
        for child in value:
            yield from seed_ints(child, seed_key)
    elif type(value) is int and seed_key:
        yield value


def seed_custody():
    """Fresh conservative scan of declarations and physical outputs, excluding only us."""
    sources = {TRAIN / "corpus.json"}
    for directory, dirs, files in os.walk(LOCAL / "evidence"):
        here = Path(directory)
        dirs[:] = [d for d in dirs if here / d != HERE and d not in
                   ("development", "confirmation", "public", "screen", "confirm", "__pycache__")]
        for name in files:
            if not name.endswith(".json"):
                continue
            is_fixture = here.name.endswith("seeds") and re.fullmatch(r"T(?:[1-9]|10)\.json", name)
            if is_fixture or re.search(r"(^|[-_])(registration|prereg|preregistration|plan|protocol|contract)([-_.]|$)", name):
                sources.add(here / name)
    for task in TASKS:
        f = P / "vla_lab/eval_seeds" / f"{task}.json"
        public = load(f)
        need(public["task"] == task and public["seeds"] == list(range(100000, 100050)),
             "public seed fixture changed")
        sources.add(f)
    need(len(SEEDS) == 5 and all(s in range(4000, 4050) for s in SEEDS), "invalid TRAIN seeds")
    for path in sorted(sources):
        need(set(SEEDS).isdisjoint(seed_ints(load(path))), f"seed reservation overlap: {path}")
    for root in (LOCAL / "evidence", W / "datasets"):
        need(root.is_dir(), f"missing collision scan root: {root}")
        for directory, dirs, _ in os.walk(root):
            here = Path(directory)
            dirs[:] = [d for d in dirs if here / d != HERE]
            for name in dirs:
                match = re.fullmatch(r"seed-(\d+)(?:\.pending)?", name)
                need(not match or int(match[1]) not in SEEDS, f"preexisting physical seed: {here / name}")
    return {str(path): sha(path) for path in sorted(sources)}


def source_hashes():
    need(sha(PRIOR) == PRIOR_SHA and sha(ACTOR) == ACTOR_SHA
         and sha(V / "evaluate.py") == EVALUATOR_SHA, "frozen prior acquisition/actor/evaluator drift")
    paths = [HERE / "acquire.py", HERE / "test_acquire.py", HERE / "run.bash", E / "runstage.bash",
             PRIOR, ACTOR, CONTROL_REFERENCE, V / "evaluate.py", V / "audit_completion.py", V / "test_evaluate.py",
             TRAIN / "actor-contract.json", TRAIN / "corpus.json", TRAIN / "run_actor.py",
             TRAIN / "verify_actor_stage.py",
             N / "code/eval_round2.py", E / "code/evaluate_iteration.py",
             P / "run_python.sh", P / "vla_lab/collect_recap_rollouts.sh",
             P / "vla_lab/eval_horizons.json", W / "lab-env.bash"]
    paths += [P / "vla_lab/scripts" / name for name in
              ("collect_recap_rollouts.py", "build_recap_mixed.py", "meter_human_study.py",
               "sim_env.py", "eval_smolvla.py")]
    paths += [P / "scripts" / name for name in ("rby1_format.py", "project_paths.py")]
    for base, name in ((E, "registration.sha256"), (E / "code", "training-seal.sha256"),
                       (N, "round2-source-seal.sha256"),
                       (W / "score-recovery-20261126/checkout", "evaluation-fixtures.sha256"),
                       (W / "score-recovery-20261126/checkout", "scene-fixtures.sha256")):
        seal = base / name
        paths.append(seal)
        for line in seal.read_text().splitlines():
            expected, filename = line.split(maxsplit=1)
            relative_base = P if name in ("evaluation-fixtures.sha256", "scene-fixtures.sha256") else base
            path = (relative_base / filename.removeprefix("*")).resolve()
            need(sha(path) == expected, f"existing source seal mismatch: {path}")
            paths.append(path)
    need(load(P / "vla_lab/eval_horizons.json") == load(E / "fixtures/eval_horizons.json"),
         "collector horizons differ from official evaluation")
    return {str(path): sha(path) for path in sorted(set(paths))}


def behavior_policy():
    from collect_recap_rollouts import policy_identity

    need(sha(MODEL / "model.safetensors") == MODEL_SHA, "R5 model drift")
    config = load(MODEL / "config.json")
    need(config["chunk_size"] == 50 and config["n_action_steps"] == 50, "action-clock drift")
    from evaluate_iteration import policy
    actual = policy(MODEL)
    need(actual["model_sha256"] == MODEL_SHA and actual["tree_sha256"] == TREE_SHA, "R5 full artifact tree drift")
    need(sha(ACTOR) == ACTOR_SHA, "actual completed R5 actor audit drift")
    audit = load(ACTOR)
    need(audit["verified"] is True and audit["role"] == "train"
         and audit["model_sha256"] == MODEL_SHA and audit["model_path"] == str(MODEL)
         and audit["optimizer_main_draws"] == 24000 and audit["auxiliary_draws"] == 3000,
         "not the completed actual R5 optimizer")
    return policy_identity(MODEL)


def register():
    need(not REG.exists() and not OUTPUT.exists(), "registration requires a fresh acquisition")
    need(not (HERE / "intents").exists() and not (HERE / "receipts").exists(), "prior execution artifacts")
    gate = rejection_gate()
    custody = seed_custody()
    sources = source_hashes()
    policy = behavior_policy()
    doc = {"kind": "round04-r5-train-acquisition-v1", "registered_unix_ns": time.time_ns(),
           "rejection": gate, "behavior_policy": policy, "model_sha256": MODEL_SHA,
           "evaluation_tree_sha256": TREE_SHA, "seed_population": {t: list(SEEDS) for t in TASKS},
           "horizons": load(E / "fixtures/eval_horizons.json"), "source_sha256": sources,
           "prior_declarations_sha256": custody, "output": str(OUTPUT),
           "fixed_control": {"fps": 15, "chunk_size": 50, "n_action_steps": 50,
                             "success_rule": "success_original", "device": "cuda:0"},
           "has_scripted_interventions": False, "human_control": False,
           "eligible_for_policy_evaluation": False, "split": "train"}
    need(not official_active(), "R5 evaluator resumed before registration")
    save(REG, doc)
    return doc


def verify():
    doc = load(REG)
    need(doc["kind"] == "round04-r5-train-acquisition-v1" and doc["split"] == "train"
         and doc["seed_population"] == {t: list(SEEDS) for t in TASKS}
         and doc["output"] == str(OUTPUT) and doc["has_scripted_interventions"] is False
         and doc["human_control"] is False and doc["eligible_for_policy_evaluation"] is False,
         "acquisition scope drift")
    need(doc["model_sha256"] == MODEL_SHA and doc["evaluation_tree_sha256"] == TREE_SHA
         and doc["behavior_policy"] == behavior_policy(), "frozen behavior changed")
    need(doc["fixed_control"] == {"fps": 15, "chunk_size": 50, "n_action_steps": 50,
                                 "success_rule": "success_original", "device": "cuda:0"}
         and doc["horizons"] == load(E / "fixtures/eval_horizons.json"), "control drift")
    need(doc["source_sha256"] == source_hashes(), "execution source drift")
    for path, expected in doc["prior_declarations_sha256"].items():
        need(sha(path) == expected, f"prior declaration changed: {path}")
    seed_custody()  # Detect new competing reservations as well as the frozen set.
    need(doc["rejection"] == rejection_gate(), "scientific rejection evidence changed")
    return doc


def label(task):
    need(task in TASKS, "unregistered task")
    return f"explorerecap-round04-r5-{task}-4040-4041-4042-4043-4044"


def command(task):
    label(task)
    return ["./vla_lab/collect_recap_rollouts.sh", "--task", task, "--seeds",
            *map(str, SEEDS), "--split", "train", "--output", str(OUTPUT),
            "--policy-path", str(MODEL), "--device", "cuda:0", "--n-action-steps", "50"]


def intent_path(task):
    return HERE / "intents" / f"{task}.json"


def meter_evidence(task, doc):
    intent = load(intent_path(task))
    need(intent["registration_sha256"] == sha(REG) and intent["command"] == command(task)
         and intent["task"] == task and intent["label"] == label(task)
         and intent["created_unix_ns"] >= doc["registered_unix_ns"], "intent drift")
    prefix = E / "logs" / label(task)
    meter_path = Path(str(prefix) + "-usage.json")
    command_path = Path(str(prefix) + "-command.txt")
    meter = load(meter_path)
    need(meter["command"] == command(task) and meter["exit_code"] == 0 and meter["error"] is None
         and meter["samples"] > 0 and 0 < meter["device_peak_mib"] <= 15000,
         "missing, failed, excessive, or different metered command")
    start_ns = int(datetime.fromisoformat(meter["started"]).timestamp() * 1e9)
    need(start_ns >= intent["created_unix_ns"] and meter_path.stat().st_mtime_ns >= start_ns,
         "meter predates preregistered trial")
    expected = subprocess.check_output(["bash", "-c", 'printf "%q " "$@"', "_", "sim", *command(task)], text=True)
    need(command_path.read_text() == expected + "\n", "sealed shell command mismatch")
    return {"path": str(meter_path), "sha256": sha(meter_path),
            "command_path": str(command_path), "command_sha256": sha(command_path),
            "intent_sha256": sha(intent_path(task))}


def validate_physical_capture(folder, manifest, count):
    """Re-open every recorded numeric row and all three original encoded videos."""
    from collect_recap_rollouts import validate_saved_dataset
    from rby1_format import IMAGE_SHAPES
    control = load(CONTROL_REFERENCE)
    for key in ("fps", "n_action_steps", "physics_dt", "camera_paths", "self_collision",
                "joint_names", "action_names", "camera_keys", "mapping", "camera_processing",
                "index_semantics", "outcome_semantics"):
        need(manifest[key] == control[key], "original control contract drift: " + key)
    with np.load(folder / "execution.npz", allow_pickle=False) as x:
        need(set(x.files) == {"states", "actions", "simulator_targets", "camera_times"},
             "unexpected autonomous execution arrays")
        for key, shape in (("states", (count, 16)), ("actions", (count, 16)),
                           ("simulator_targets", (count, 18)), ("camera_times", (count, 3))):
            need(x[key].shape == shape and np.isfinite(x[key]).all(), "invalid physical array: " + key)
        need((np.diff(x["camera_times"], axis=0) >= 0).all(), "nonmonotone original camera clocks")
        validate_saved_dataset(folder / "dataset", x["states"], x["actions"], IMAGE_SHAPES)
    with np.load(folder / "terminal_observation.npz", allow_pickle=False) as z:
        need(z["camera_times"].shape == (3,) and np.isfinite(z["camera_times"]).all(),
             "invalid terminal camera clocks")


def inspect_task(task, doc):
    from build_recap_mixed import rollout_records

    root = OUTPUT / "train" / task
    need(root.is_dir() and {p.name for p in root.iterdir()} == {f"seed-{s}" for s in SEEDS},
         "missing, extra, or interrupted episode directory")
    rows = []
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        manifest = folder / "manifest.json"
        m = load(manifest)
        need(manifest.stat().st_mtime_ns >= load(intent_path(task))["created_unix_ns"],
             "physical episode predates collection intent")
        need(m["policy"] == doc["behavior_policy"] and m["n_action_steps"] == 50
             and m["policy_device"] == "cuda:0", "wrong policy or action clock")
        need(m["action_source"] == "autonomous_policy" and m["success_label_source"] == "success_original",
             "non-autonomous or relabeled physical episode")
        need(m["self_collision"] is True and m["scene_sha256"] ==
             doc["source_sha256"][str(P / "environments" / f"T{int(task[1:]):02d}.usd")],
             "scene/collision configuration drift")
        need(set(m["sources_sha256"]) == {"vla_lab/eval_horizons.json",
             "vla_lab/scripts/collect_recap_rollouts.py", "vla_lab/scripts/sim_env.py",
             "scripts/rby1_format.py", "vla_lab/scripts/eval_smolvla.py"}, "incomplete provenance")
        for relative, digest in m["sources_sha256"].items():
            path = str((P / relative).resolve())
            need(doc["source_sha256"].get(path) == digest == sha(path), "collector provenance mismatch")
        [record] = rollout_records(folder, task, seed, doc["horizons"][task])
        validate_physical_capture(folder, m, record["row_count"])
        rows.append({"task": task, "seed": seed, "split": "train", "episode_dir": str(folder),
                     "original_success": record["success"], "actions": record["row_count"],
                     "manifest_sha256": sha(manifest), "execution_sha256": sha(folder / "execution.npz"),
                     "terminal_sha256": sha(folder / "terminal_observation.npz"),
                     "numeric_sha256": record["numeric_sha256"],
                     "artifact_tree_sha256": artifact_tree(folder),
                     "behavior_policy_sha256": doc["behavior_policy"]["sha256"]})
    return rows


def artifact_tree(folder):
    files = {str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob("*")) if path.is_file()}
    need(files, "empty physical episode")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def audit_task(task):
    doc = verify()
    meter = meter_evidence(task, doc)
    rows = inspect_task(task, doc)
    receipt = {"kind": "round04-sealed-train-task-v1", "registration_sha256": sha(REG),
               "task": task, "meter": meter, "episodes": rows}
    same_or_save(HERE / "receipts" / f"{task}.json", receipt)
    return receipt


def run_task(task):
    verify()
    receipt = HERE / "receipts" / f"{task}.json"
    if receipt.exists():
        return audit_task(task)
    need(not intent_path(task).exists() and not (OUTPUT / "train" / task).exists(),
         "partial/prior attempt: inspect; never automatically replay or overwrite")
    need(not list((E / "logs").glob(label(task) + "*")), "preexisting metered stage")
    need(not official_active(), "R5 evaluator resumed before physical intent")
    save(intent_path(task), {"task": task, "label": label(task), "registration_sha256": sha(REG),
                             "command": command(task), "created_unix_ns": time.time_ns()})
    subprocess.run([str(E / "runstage.bash"), label(task), "sim", *command(task)], cwd=P, check=True)
    return audit_task(task)


def finalize():
    verify()
    episodes = []
    for task in TASKS:
        need((HERE / "receipts" / f"{task}.json").is_file(), "unsealed task in cohort")
        episodes.extend(audit_task(task)["episodes"])
    need(len(episodes) == len({(e["task"], e["seed"]) for e in episodes}) == 50, "incomplete balanced cohort")
    result = {"kind": "sealed-next-recap-train-cohort-v1", "episodes": episodes,
              "registration_sha256": sha(REG), "calibration_cohort": {t: list(SEEDS) for t in TASKS},
              "rollouts_complete": True, "has_scripted_interventions": False,
              "eligible_for_policy_evaluation": False}
    same_or_save(HERE / "full-train-cohort.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    for name in ("check-inputs", "check", "register", "verify", "finalize"):
        sub.add_parser(name)
    for name in ("run", "audit"):
        sub.add_parser(name).add_argument("task", choices=TASKS)
    args = parser.parse_args()
    if args.op == "check-inputs":
        seed_custody(); source_hashes(); behavior_policy()
        print("INPUTS_ONLY: fresh TRAIN seeds and frozen actual R5, no official outcomes, registration, or execution")
    elif args.op == "check":
        rejection_gate(); seed_custody(); source_hashes(); behavior_policy()
        print("READY: independently verified rejection, fresh TRAIN seeds, frozen sources; no writes")
    elif args.op == "register":
        register(); print("REGISTERED", sha(REG))
    elif args.op == "verify":
        verify(); print("VERIFIED_REGISTRATION", sha(REG))
    elif args.op == "finalize":
        result = finalize(); print("VERIFIED_TRAIN_COHORT", len(result["episodes"]))
    else:
        result = run_task(args.task) if args.op == "run" else audit_task(args.task)
        print("VERIFIED_TRAIN_TASK", args.task, len(result["episodes"]))


if __name__ == "__main__":
    main()
