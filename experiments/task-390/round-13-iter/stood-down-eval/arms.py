"""Round13-iter evaluation populations (round-13-iter/make_eval.py): candidate = B0 + Round13 T7/T10 + T3/T9 of the
latest iteration whose development screen passed (Round12-iter, else Round09-vlm T3 and B0 on T9; source_t3_t9()).
Round12-iter text: Round12-iter evaluation populations (round-12-iter/make_eval.py): candidate = B0 + Round12 T3/T9 + T7/T10 of the
latest iteration whose development screen passed (Round11-iter, else Round09-vlm; source_t7_t10()).
Round11-iter text: Round11-iter evaluation populations (round-11-iter/make_eval.py): candidate = B0 + Round09-vlm T3 + Round11 T7/T10.
Round06-spec text: Round06-spec evaluation populations: candidate = B0 with per-task RECAP specialists on T3, T7, T10.

TASK-390 2026-11-30 (Claude). On T3, T7 and T10 the candidate is that task's specialist
(actor-ready-<task>/deploy/pretrained_model, actor_specialist.py), evaluated fresh with the stock command. On the
other seven tasks the candidate is B0 itself (same weights, stock command and seeds), so its groups there are B0's
reused groups. R1 and B0 are reused exactly as in Round04p-06 (development 9390-9393 from round-04b-plain,
confirmation 9560-9579 from round-04c-controls). Every group used must pass check_group.
"""
import json
from pathlib import Path

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
TASKS = tuple(f"T{i}" for i in range(1, 11))
ARMS = ("candidate", "R1", "B0")
FRESH = ("T7", "T10")  # Round13-iter specialists
HORIZONS = E / "fixtures/eval_horizons.json"
B0P = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
R1P = W / "runs/recap-pair/R1/deploy/pretrained_model"
def source_t3_t9():
    """Fixed 2026-12-02 11:00 before any Round12 evaluation: the Round12 T3/T9 specialists if the Round12 development
    screen passed (development seeds only); otherwise T3 is the Round09-vlm specialist and T9 is B0 (None).
    Returns {task: (folder or None, stage label prefix or None)}."""
    passed = json.loads((E / "round-12-iter/development-report.json").read_text())["criterion_passed"]
    if type(passed) is not bool:
        raise ValueError("Round12 development report incomplete")
    if passed:
        return {"T3": (E / "round-12-iter", "eval-round12"), "T9": (E / "round-12-iter", "eval-round12")}
    return {"T3": (E / "round-09-vlm", "eval-round9vlm"), "T9": (None, None)}


TARGET = ("T3", "T7", "T9", "T10") if source_t3_t9()["T9"][0] is not None else ("T3", "T7", "T10")


def spec(task):
    return (V if task in FRESH else source_t3_t9()[task][0]) / f"actor-ready-{task}/deploy/pretrained_model"
PHASES = {
    "development": dict(episodes=4, seeds=E / "round-04b-plain/development-seeds",
                        R1=(E / "round-04b-plain/development/R1", "eval-round4b-development-R1"),
                        B0=(E / "round-04b-plain/development/B0", "eval-round4b-development-B0")),
    "confirmation": dict(episodes=20, seeds=E / "round-04c-controls/confirmation-seeds",
                         R1=(E / "round-04c-controls/confirmation/R1", "eval-round4c-confirmation-R1"),
                         B0=(E / "round-04c-controls/confirmation/B0", "eval-round4c-confirmation-B0")),
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def policy(arm, task):
    if arm == "candidate":
        return spec(task) if task in TARGET else B0P
    return {"R1": R1P, "B0": B0P}[arm]


def group(phase, arm, task):
    """(output directory, metered stage label prefix) of one arm's group on one task."""
    if arm == "candidate" and task in FRESH:  # Round13 T7/T10: fresh
        return V / phase / "candidate", f"eval-round13-{phase}-candidate"
    if arm == "candidate" and task in TARGET:  # T3/T9: the source iteration's own groups, reused
        folder, prefix = source_t3_t9()[task]
        return folder / phase / "candidate", f"{prefix}-{phase}-candidate"
    return PHASES[phase]["B0" if arm == "candidate" else arm]


def seeds(phase):
    d = PHASES[phase]["seeds"]
    first = load(d / "T1.json")["seeds"]
    need(len(first) == PHASES[phase]["episodes"] and all(load(d / f"{t}.json")["seeds"] == first for t in TASKS),
         f"{phase}: seed fixture differs between tasks or from the episode count")
    return first


def command(phase, arm, task):
    p = PHASES[phase]
    out, _ = group(phase, arm, task)
    return ["./run_python.sh", "vla_lab/scripts/eval_smolvla.py", "--task", task, "--seeds-dir", str(p["seeds"]),
            "--episodes", str(p["episodes"]), "--policy-path", str(policy(arm, task)), "--output", str(out),
            "--horizons", str(HORIZONS), "--n-action-steps", "50", "--no-video", "--device", "cuda:0"]


def check_group(phase, arm, task):
    """Rows of one complete, metered stock-evaluator group with the expected command; raises otherwise."""
    out, label = group(phase, arm, task)
    path = out / task / "episodes.json"
    rows = load(path)
    summary = load(out / task / "summary.json")
    usage = load(E / "logs" / f"{label}-{task}-usage.json")
    need(sorted(r["seed"] for r in rows) == sorted(seeds(phase)) and len(rows) == len(seeds(phase)),
         f"{phase}/{arm}/{task}: seeds differ from the fixture")
    need(all(r["task"] == task and isinstance(r["success"], bool) for r in rows), f"{phase}/{arm}/{task}: bad rows")
    need(summary["task"] == task and summary["policy_path"] == str(policy(arm, task))
         and summary["horizon_steps"] == load(HORIZONS)[task]
         and summary["successes"] == sum(r["success"] for r in rows), f"{phase}/{arm}/{task}: summary mismatch")
    need(usage["command"] == command(phase, arm, task), f"{phase}/{arm}/{task}: command differs")
    need(usage["exit_code"] == 0 and usage["error"] is None and 0 < usage["device_peak_mib"] <= 15000,
         f"{phase}/{arm}/{task}: unmetered or failed evaluation group")
    return rows, path


def check_reused(phase):
    for arm in ("R1", "B0"):
        for task in TASKS:
            check_group(phase, arm, task)
    for task in TASKS:
        if task not in FRESH:
            check_group(phase, "candidate", task)  # B0's own group, or the T3/T9 source iteration's group
    return True


if __name__ == "__main__":
    import sys
    print(json.dumps({ph: check_reused(ph) for ph in sys.argv[1:]}))
