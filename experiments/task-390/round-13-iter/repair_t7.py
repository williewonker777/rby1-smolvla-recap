"""Round13-iter copy of t7-repair-v2/repair_v2.py (round-13-iter/make_repair.py): parents of the Round09 VLM or the Round11
T7 specialist. Source text: T7 recipe v2 driver (t7-repair-v2/make_driver.py): round-11-iter/repair_iter.py with the T7 v2 collector
(t7-repair-v2/repair_t7_v2.py) in place of the frozen component collector. Source text: Round11-iter copy of round-06-repeat/repair_repeats.py (make_repair.py lists every change): the parent is a failed
TRAIN rollout of the Round09 VLM specialist of its task (T7 or T10).
Source text: Round06 scripted correction of one failed repeated B0 TRAIN rollout (pi*0.6 corrections; CPU-free GPU sim).

TASK-390 2026-11-29 (Claude, user-approved option (b)). Same dispatch as every earlier round
(next-round/code/round2_repair.py: frozen task recipes T3 grasp, T7 component, T10 fixture, their
original failure detectors and teacher plans): the collector replays the parent's recorded actions
bit for bit until its own measured failure trigger, then the scripted privileged teacher takes over
without reset; no trigger means no takeover (the child is then excluded from training). Only the
parent check changes, because the frozen collectors hard-code the Round01 seeds and policy: here the
parent must be a completed, failed (horizon) TRAIN rollout of B0 from round-06-repeat/collect_repeats.py.
Usage: repair_repeats.py --task T --parent .../autonomous/r<k>/train/T/seed-S --output .../repairs/r<k>
(writes OUTPUT/train/T/seed-S, the layout runstage.bash verifies for repair-* labels)
"""
import argparse
import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(E / "next-round/code"), str(E / "followup/code"), str(E / "code"), str(E / "code/train-lib")]
import round2_repair as baseline  # noqa: E402  (frozen COLLECTORS / RECIPE / plugin loader)

PARENT_POLICY_SHA = {'T7': ('afa31f6aadc33f1ade48699a64437efdc6ad34138698231d58bcf2dab42f4d94', '8e2113810d39a9badc54acc63e2bb181a8b5279a1b5a3d4e98aedc1e74a98c8b')}  # Round13-iter: Round09 VLM or Round11 T7 specialist
COLLECTOR = Path(__file__).resolve().parents[1] / "t7-repair-v2/repair_t7_v2.py"  # Round13-iter: the tested v2 collector
COLLECTOR_SHA = "ba4f2104c12adb396935daf3c30064d3e70b9c7fb6b9ef5c88b7a6173aac4cc7"
TASKS = ("T7",)  # T7 recipe v2


def need(ok, message):
    if not ok:
        raise ValueError(message)


def validate(parent, task):
    m = json.loads((parent / "manifest.json").read_text())
    need(m["split"] == "train" and m["train_eligible"] is True and m["task"] == task
         and 4000 <= m["seed"] < 4050 and m["action_source"] == "autonomous_policy"
         and m["success_original"] is False and m["termination"] == "horizon"
         and m["executed_actions"] == m["horizon"] and m["policy"]["sha256"] in PARENT_POLICY_SHA.get(task, ())
         and isinstance(m.get("noise_seed"), int) and isinstance(m.get("repeat"), int)
         and parent.name == f"seed-{m['seed']}" and parent.parent.name == task
         and parent.parents[2].name == f"r{m['repeat']}"
         and not parent.name.endswith(".pending") and not (parent / "error.json").exists(),
         "require a completed failed Round09-specialist TRAIN rollout")
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    parent = a.parent.resolve()
    m = validate(parent, a.task)
    need(a.output.resolve().name == f"r{m['repeat']}", "output root must be the parent's repeat")
    import hashlib
    need(hashlib.sha256(COLLECTOR.read_bytes()).hexdigest() == COLLECTOR_SHA, "T7 v2 collector changed")
    mods = [baseline.plugin(COLLECTOR)]  # T7 recipe v2: one collector (v1 trigger first, then v2)
    base = mods[0]
    if len(mods) > 1:  # same composition as round2_repair.collect
        detectors, plans, active = [x.failure_evidence for x in mods], [x.recovery_plan for x in mods], {}

        def combined(h, ctx, t):
            for i in range(len(detectors) - 1, -1, -1):
                proof = detectors[i](h, ctx, t)
                if proof is not None:
                    active["plan"] = i
                    return proof
            return None

        def plan(o, ctx):
            yield from plans[active["plan"]](o, ctx)
        base.failure_evidence, base.recovery_plan = combined, plan

    def validate_parent(path):
        need(Path(path).resolve() == parent, "collector parent changed")
        return dict(m)
    base.validate_parent = validate_parent
    sys.argv = [str(COLLECTOR), "--parent", str(parent), "--output", str(a.output)]
    base.main()


if __name__ == "__main__":
    main()
