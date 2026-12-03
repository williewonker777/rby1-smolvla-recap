"""Fail-closed, 50-trial TRAIN acquisition from the scientifically rejected R4.

No simulator import or launch except the explicit ``run`` command. Registration
is immutable; partial physical output is never silently resumed or overwritten.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


HERE = Path(__file__).resolve().parent
E = HERE.parent
N = E / "next-round"
LOCAL = E.parent.parent
W = LOCAL / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
MODEL = N / "specialist-ready/deploy/pretrained_model"
OUTPUT = HERE / "autonomous"
REG = HERE / "registration.json"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4035, 4040))
MODEL_SHA = "80047244e29722068e9a865505450e9aeb52538795bb685bef80d1e9407cf842"
TREE_SHA = "9c7e8e7155016e6bda0e7e5c72eff0ee558a9df629a7f86b3b215b8d4356fd40"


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
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


def same_or_save(path, value):
    if Path(path).exists():
        need(load(path) == value, f"sealed receipt changed: {path}")
    else:
        save(path, value)


def official_active():
    """Do not infer terminal state solely from an observation timeout."""
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if str(N / "code/eval_round2.py").encode() in args and b"run" in args:
            return True
        if any(arg.startswith(b"eval-round2-") for arg in args):
            return True
    return False


def rejection_gate():
    import eval_round2 as ev

    need(not official_active(), "official evaluator still active")
    result = ev.verify_result()
    need(result["status"] == "scientific" and result["phase"] == "development",
         "this lane requires the completed R4 development rejection")
    r, p = ev.plan()  # Hash-checks all three checkpoint trees and seed fixtures.
    candidate = p["policies"]["candidate"]
    need(candidate["path"] == str(MODEL) and candidate["model_sha256"] == MODEL_SHA
         and candidate["tree_sha256"] == TREE_SHA, "wrong rejected candidate")
    totals = {arm: ev.scores("development", arm, r, p)[1]
              for arm in ("candidate", "R1", "B0")}
    for arm in totals:
        for task in TASKS:
            receipt = load(N / "development" / arm / task / "receipt.json")
            usage = load(receipt["meter"]["path"])
            need(usage["command"] == receipt["command"], "evaluation meter command drift")
    terminal = Path(result["path"])
    detail = load(terminal)["detail"]
    report = N / "development-report.json"
    need(load(report) == detail and detail["totals"] == totals
         and detail["criterion_passed"] is False and detail["selection_only"] is True,
         "stored rejection does not match all independently audited trials")
    need(not (totals["candidate"] > totals["R1"] and totals["candidate"] >= totals["B0"]),
         "candidate was not scientifically rejected")
    need(not (N / "development-pass.json").exists() and not (N / "completion.json").exists(),
         "contradictory accepted candidate")
    need(not official_active(), "evaluator restarted during verification")
    return {"terminal_sha256": sha(terminal), "report_sha256": sha(report),
            "plan_sha256": sha(N / "plan.json"), "audited_task_groups": 30,
            "audited_trials": 120,
            "receipts_sha256": {f"{arm}/{task}": sha(N / "development" / arm / task / "receipt.json")
                                for arm in ("candidate", "R1", "B0") for task in TASKS}}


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
    sources = {N / "corpus.json"}
    for directory, dirs, files in os.walk(LOCAL / "evidence"):
        here = Path(directory)
        dirs[:] = [d for d in dirs if here / d != HERE and d not in
                   ("development", "confirmation", "public", "screen", "confirm", "__pycache__")]
        for name in files:
            if not name.endswith(".json"):
                continue
            is_fixture = here.name.endswith("seeds") and re.fullmatch(r"T(?:[1-9]|10)\.json", name)
            if is_fixture or re.search(r"(^|[-_])(registration|prereg|preregistration|plan|protocol)([-_.]|$)", name):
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
    paths = [HERE / "acquire.py", HERE / "run.bash", E / "runstage.bash",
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

    need(sha(MODEL / "model.safetensors") == MODEL_SHA, "R4 model drift")
    config = load(MODEL / "config.json")
    need(config["chunk_size"] == 50 and config["n_action_steps"] == 50, "action-clock drift")
    return policy_identity(MODEL)


def register():
    need(not REG.exists() and not OUTPUT.exists(), "registration requires a fresh acquisition")
    need(not (HERE / "intents").exists() and not (HERE / "receipts").exists(), "prior execution artifacts")
    gate = rejection_gate()
    custody = seed_custody()
    sources = source_hashes()
    policy = behavior_policy()
    doc = {"kind": "round03-r4-train-acquisition-v1", "registered_unix_ns": time.time_ns(),
           "rejection": gate, "behavior_policy": policy, "model_sha256": MODEL_SHA,
           "evaluation_tree_sha256": TREE_SHA, "seed_population": {t: list(SEEDS) for t in TASKS},
           "horizons": load(E / "fixtures/eval_horizons.json"), "source_sha256": sources,
           "prior_declarations_sha256": custody, "output": str(OUTPUT),
           "fixed_control": {"fps": 15, "chunk_size": 50, "n_action_steps": 50,
                             "success_rule": "success_original", "device": "cuda:0"},
           "has_scripted_interventions": False, "human_control": False,
           "eligible_for_policy_evaluation": False, "split": "train"}
    save(REG, doc)
    return doc


def verify():
    doc = load(REG)
    need(doc["kind"] == "round03-r4-train-acquisition-v1" and doc["split"] == "train"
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
    return f"explorerecap-round03-r4-{task}-4035-4036-4037-4038-4039"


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
    receipt = {"kind": "round03-sealed-train-task-v1", "registration_sha256": sha(REG),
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
    for name in ("check", "register", "verify", "finalize"):
        sub.add_parser(name)
    for name in ("run", "audit"):
        sub.add_parser(name).add_argument("task", choices=TASKS)
    args = parser.parse_args()
    if args.op == "check":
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
