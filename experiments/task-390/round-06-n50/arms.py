"""Round06-N50 copy of round-06-repeat/arms.py (round-06-n50/make_copies.py lists every change).
Source text: Round06 copy of round-04r-mc/arms.py (round-06-repeat/make_copies.py lists every change).
Source text: Round04r evaluation populations (copy of round-04q-smooth/arms.py; only the candidate names change).

Round04q text: Round04q evaluation populations (copy of round-04p-paper/arms.py; only the candidate names change).

Round04p text: evaluation populations, shared by eval.bash, report.py and round-05p-acquisition/acquire.py.

Changed 2026-11-29 14:23, before any Round04p evaluation (Claude, delegated design): only the candidate
is evaluated. R1 and B0 are reused from their earlier runs of the same stock command (same evaluator file,
dated 2026-11-24, and the same horizon fixture, dated 2026-11-27) on the same seeds, unchanged:
  development   9390-9393: round-04b-plain/development/{R1,B0}     (2026-11-28; R1 17/40, B0 23/40)
  confirmation  9560-9579: round-04c-controls/confirmation/{R1,B0} (2026-11-29)
The comparison stays paired by seed and task. This saves about 3.5 h of development and 13 h of
confirmation GPU time per candidate. The originally fixed seeds 9410-9413 / 9600-9619 were never
evaluated. Every group used, reused or new, must pass check_group before any outcome is read.
"""
import json
from pathlib import Path

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
TASKS = tuple(f"T{i}" for i in range(1, 11))
ARMS = ("candidate", "R1", "B0")
HORIZONS = E / "fixtures/eval_horizons.json"
POLICY = {"candidate": V / "actor-ready/deploy/pretrained_model",
          "R1": W / "runs/recap-pair/R1/deploy/pretrained_model",
          "B0": W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"}
PHASES = {
    "development": dict(episodes=4, seeds=E / "round-04b-plain/development-seeds", groups={
        "candidate": (V / "development/candidate", "eval-round6n50-development-candidate"),
        "R1": (E / "round-04b-plain/development/R1", "eval-round4b-development-R1"),
        "B0": (E / "round-04b-plain/development/B0", "eval-round4b-development-B0")}),
    "confirmation": dict(episodes=20, seeds=E / "round-04c-controls/confirmation-seeds", groups={
        "candidate": (V / "confirmation/candidate", "eval-round6n50-confirmation-candidate"),
        "R1": (E / "round-04c-controls/confirmation/R1", "eval-round4c-confirmation-R1"),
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


def check_reused(phase):
    for arm in ("R1", "B0"):
        for task in TASKS:
            check_group(phase, arm, task)
    return True


if __name__ == "__main__":
    import sys
    print(json.dumps({ph: check_reused(ph) for ph in sys.argv[1:]}))
