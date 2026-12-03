"""Round05p evaluation populations, shared by eval.bash and report.py (copy of round-04p-paper/arms.py).

2026-11-29 14:23, before any Round04p or Round05p evaluation (Claude, delegated design): only the
candidate P2 is evaluated. P1 (the Round04p candidate) and B0 are reused from their runs of the same
stock command on the same seeds:
  development   9390-9393: P1 = round-04p-paper/development/candidate, B0 = round-04b-plain/development/B0
  confirmation  9560-9579: P1 = round-04p-paper/confirmation/candidate, B0 = round-04c-controls/confirmation/B0
P1 has confirmation groups only when Round04p passed its development screen; otherwise the P1 comparison
(reported, never gated) is left out of the confirmation. The seeds 9420-9423 / 9620-9639 fixed earlier
were never evaluated. Every group used must pass check_group before any outcome is read.
"""
import json
from pathlib import Path

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
TASKS = tuple(f"T{i}" for i in range(1, 11))
HORIZONS = E / "fixtures/eval_horizons.json"
POLICY = {"candidate": V / "actor-ready/deploy/pretrained_model",
          "P1": E / "round-04p-paper/actor-ready/deploy/pretrained_model",
          "B0": W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"}
PHASES = {
    "development": dict(episodes=4, seeds=E / "round-04b-plain/development-seeds", groups={
        "candidate": (V / "development/candidate", "eval-round5p-development-candidate"),
        "P1": (E / "round-04p-paper/development/candidate", "eval-round4p-development-candidate"),
        "B0": (E / "round-04b-plain/development/B0", "eval-round4b-development-B0")}),
    "confirmation": dict(episodes=20, seeds=E / "round-04c-controls/confirmation-seeds", groups={
        "candidate": (V / "confirmation/candidate", "eval-round5p-confirmation-candidate"),
        "P1": (E / "round-04p-paper/confirmation/candidate", "eval-round4p-confirmation-candidate"),
        "B0": (E / "round-04c-controls/confirmation/B0", "eval-round4c-confirmation-B0")}),
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def seeds(phase):
    d = PHASES[phase]["seeds"]
    first = load(d / "T1.json")["seeds"]
    need(len(first) == PHASES[phase]["episodes"] and all(load(d / f"{t}.json")["seeds"] == first for t in TASKS),
         f"{phase}: seed fixture differs between tasks or from the episode count")
    return first


def command(phase, arm, task):
    p = PHASES[phase]
    return ["./run_python.sh", "vla_lab/scripts/eval_smolvla.py", "--task", task, "--seeds-dir", str(p["seeds"]),
            "--episodes", str(p["episodes"]), "--policy-path", str(POLICY[arm]), "--output", str(p["groups"][arm][0]),
            "--horizons", str(HORIZONS), "--n-action-steps", "50", "--no-video", "--device", "cuda:0"]


def check_group(phase, arm, task):
    """Rows of one complete, metered stock-evaluator group with the expected command; raises otherwise."""
    out, label = PHASES[phase]["groups"][arm]
    path = out / task / "episodes.json"
    rows = load(path)
    summary = load(out / task / "summary.json")
    usage = load(E / "logs" / f"{label}-{task}-usage.json")
    need(sorted(r["seed"] for r in rows) == sorted(seeds(phase)) and len(rows) == len(seeds(phase)),
         f"{phase}/{arm}/{task}: seeds differ from the fixture")
    need(all(r["task"] == task and isinstance(r["success"], bool) for r in rows), f"{phase}/{arm}/{task}: bad rows")
    need(summary["task"] == task and summary["policy_path"] == str(POLICY[arm])
         and summary["horizon_steps"] == load(HORIZONS)[task]
         and summary["successes"] == sum(r["success"] for r in rows), f"{phase}/{arm}/{task}: summary mismatch")
    need(usage["command"] == command(phase, arm, task), f"{phase}/{arm}/{task}: command differs")
    need(usage["exit_code"] == 0 and usage["error"] is None and 0 < usage["device_peak_mib"] <= 15000,
         f"{phase}/{arm}/{task}: unmetered or failed evaluation group")
    return rows, path


def arms(phase):
    """Arms compared in a phase: P1 joins the confirmation only if Round04p has confirmation groups."""
    if phase == "development" or (PHASES[phase]["groups"]["P1"][0] / "T1/episodes.json").exists():
        return ("candidate", "P1", "B0")
    return ("candidate", "B0")


def check_reused(phase):
    for arm in arms(phase)[1:]:
        for task in TASKS:
            check_group(phase, arm, task)
    return arms(phase)


if __name__ == "__main__":
    import sys
    print(json.dumps({ph: check_reused(ph) for ph in sys.argv[1:]}))
