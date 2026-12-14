"""Recompute the released public paired results using only the compact CSV."""
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

TASKS = [f"T{i}" for i in range(1, 11)]
SEEDS = list(range(100000, 100050))
STAGES = ["approach", "grasp", "transport", "place", "timeout", "unknown"]
ARMS = {"B0": "b0", "O50-100k": "o50_100k", "O50-200k-FP32": "fp32_200k"}


def compare(groups):
    signs = Counter(d for group in groups for d in group)
    wins, losses = signs[1], signs[-1]
    pairs = sum(signs.values())
    discordant = wins + losses
    p = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1))
            / 2 ** discordant) if discordant else 1.0
    rng = random.Random(0)
    draws = sorted(sum(sum(g[rng.randrange(len(g))] for _ in g) for g in groups)
                   for _ in range(10_000))
    return {
        "pairs": pairs, "wins": wins, "losses": losses,
        "difference_pp": (wins - losses) * 100 / pairs,
        "boot95_pp": [draws[i] * 100 / pairs for i in (249, 9749)],
        "mcnemar_exact_two_sided": p,
    }


def read_report(path):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["task"], int(r["seed"])) for r in rows]
    required = {(t, s) for t in TASKS for s in SEEDS}
    if set(keys) != required or len(keys) != len(required):
        raise ValueError("Expected exactly one row per T1–T10 / public seed 100000–100049")
    groups = {t: sorted((r for r in rows if r["task"] == t), key=lambda x: int(x["seed"])) for t in TASKS}
    per_arm = {}
    for arm, prefix in ARMS.items():
        per = {}
        for task, group in groups.items():
            counts = Counter(dict.fromkeys(STAGES, 0))
            n = 0
            for row in group:
                bit = row[prefix + "_success"]
                stage = row[prefix + "_failure_stage"]
                if bit == "1" and not stage:
                    n += 1
                elif bit == "0" and stage in STAGES:
                    counts[stage] += 1
                else:
                    raise ValueError(f"Invalid outcome/stage: {arm} {task} seed={row['seed']}")
            per[task] = {"successes": n, "episodes": len(group), "failures": dict(counts)}
        rates = [100 * p["successes"] / p["episodes"] for p in per.values()]
        per_arm[arm] = {
            "successes": sum(p["successes"] for p in per.values()),
            "episodes": len(rows), "mean_pct": statistics.mean(rates),
            "task_sd_pct_sample": statistics.stdev(rates), "per_task": per,
            "failures": {s: sum(p["failures"][s] for p in per.values()) for s in STAGES},
        }

    def effects(ref):
        p = ARMS[ref] + "_success"
        return compare([[int(r["fp32_200k_success"]) - int(r[p]) for r in group] for group in groups.values()])

    return {"public": per_arm, "fp32_vs_b0": effects("B0"), "fp32_vs_100k": effects("O50-100k")}


if __name__ == "__main__":
    print(json.dumps(read_report(sys.argv[1]), ensure_ascii=False, indent=2))
