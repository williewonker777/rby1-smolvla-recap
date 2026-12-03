"""TASK-390 public score of a promoted candidate (the loop goal's last step: beat B0's public 296/500).

TASK-390 2026-12-02 (Claude, delegated; fixed before any public run of a RECAP candidate). The candidate is per task: the
specialist of its round on that round's TARGET tasks, B0 itself elsewhere. On the TARGET tasks the stock evaluator ran on
the public seeds 100000-100049 (vla_lab/eval_seeds, first 50, stock horizons, n_action_steps 50, --no-video: videos are
not part of grading). On the other tasks the candidate's episodes are B0's own public episodes (same weights, seeds and
evaluator; runs/public-eval/B0, 2026-11-25, 296/500). Criterion: candidate total > 296. Reported with it: the paired
task-stratified bootstrap against B0's public episodes (verify_promotion.paired, 10,000 replicates, seed 1000).
Usage: report.py ROUND_DIR  (e.g. round-11-iter)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent
E = V.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
B0_PUBLIC = W / "runs/public-eval/B0"
B0P = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = list(range(100000, 100050))
sys.path.insert(0, str(E / "code"))
from verify_promotion import paired  # noqa: E402


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def arms_of(round_dir):
    spec = importlib.util.spec_from_file_location(f"arms_{round_dir.name.replace('-', '_')}", round_dir / "arms.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def group(folder, task, policy):
    rows = load(folder / task / "episodes.json")
    summary = load(folder / task / "summary.json")
    need([r["seed"] for r in rows] == SEEDS and all(r["task"] == task and type(r["success"]) is bool for r in rows),
         f"{folder}/{task}: not the 50 public seeds")
    need(Path(summary["policy_path"]).resolve() == Path(policy).resolve() and summary["episodes"] == 50
         and summary["successes"] == sum(r["success"] for r in rows), f"{folder}/{task}: summary mismatch")
    return np.array([float(r["success"]) for r in rows])


def main(round_name):
    rd = E / round_name
    arms = arms_of(rd)
    out_dir = V / round_name
    cand, base = np.zeros((10, 50)), np.zeros((10, 50))
    for k, task in enumerate(TASKS):
        base[k] = group(B0_PUBLIC, task, B0P)
        if task in arms.TARGET:
            cand[k] = group(out_dir, task, arms.policy("candidate", task))
        else:
            need(Path(arms.policy("candidate", task)).resolve() == B0P.resolve(), f"{task}: candidate is not B0")
            cand[k] = base[k]
    point, lower = paired(cand, base)
    doc = dict(kind="task390-public-candidate-v1", round=round_name, target=list(arms.TARGET),
               totals=dict(candidate=int(cand.sum()), B0=int(base.sum())),
               per_task=dict(candidate=dict(zip(TASKS, map(int, cand.sum(1)))), B0=dict(zip(TASKS, map(int, base.sum(1))))),
               vs_B0_pp=dict(point=point, lower95=lower), criterion="candidate public total > B0 296/500",
               criterion_passed=bool(cand.sum() > base.sum() and int(base.sum()) == 296))
    (out_dir / "public-report.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc))
    return 0 if doc["criterion_passed"] else 10


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
