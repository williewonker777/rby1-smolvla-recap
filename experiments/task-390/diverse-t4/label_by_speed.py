"""Diverse-T4 diagnostic (CPU, no gate): how the labels split the T4 rollouts by execution speed.

For the B0 T4 rollouts at speed 1 (Round13b r0/r1) and each diverse speed: episodes, successes, median length of the
successful ones, share of positive actor frames, and the median Monte Carlo advantage. If the labels encode efficiency, the
positive share rises with speed among successful rollouts. TASK-390 2026-12-03 (Claude).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parent


def main():
    corpus = json.loads((V / "corpus.json").read_text())
    z = np.load(V / "labels/value-labels.npz")
    groups = defaultdict(lambda: dict(episodes=0, successes=0, lengths=[], pos=0, frames=0, pos_success=0, frames_success=0, adv=[]))
    for e in corpus["episodes"]:
        if e["task"] != "T4" or e["source"] != "autonomous":
            continue
        speed = e.get("behavior_speed", 1.0)
        i, a, n = e["episode_index"], e["actor_start"], e["preterminal_actions"]
        y, adv = z[f"labels_{i}"][a:n], z[f"advantages_{i}"][a:n]
        g = groups[speed]
        g["episodes"] += 1
        g["successes"] += int(e["success"])
        g["pos"] += int(y.sum())
        g["frames"] += len(y)
        g["adv"].append(float(np.median(adv)))
        if e["success"]:
            g["lengths"].append(n)
            g["pos_success"] += int(y.sum())
            g["frames_success"] += len(y)
    out = {}
    for speed in sorted(groups):
        g = groups[speed]
        out[str(speed)] = dict(episodes=g["episodes"], successes=g["successes"],
                               median_success_length=float(np.median(g["lengths"])) if g["lengths"] else None,
                               positive_share=round(g["pos"] / g["frames"], 3),
                               positive_share_successes=round(g["pos_success"] / g["frames_success"], 3) if g["frames_success"] else None,
                               median_episode_advantage=round(float(np.median(g["adv"])), 4))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
