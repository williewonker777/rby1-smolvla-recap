"""Positive-label shares by source and episode outcome (diagnostic only, CPU, read-only).
usage: python3 -B label_split.py CORPUS.json value-labels.npz
"""
import json
import sys
from collections import defaultdict

import numpy as np

corpus = json.load(open(sys.argv[1]))["episodes"]
lab = np.load(sys.argv[2])
agg = defaultdict(lambda: [0, 0])
task = defaultdict(lambda: [0, 0, 0, 0])  # succ pos, succ n, fail pos, fail n (autonomous, actor frames)
early = defaultdict(lambda: [0, 0])
for e in corpus:
    f = lab[f"labels_{e['episode_index']}"][e["actor_start"]:]
    key = (e["source"], "success" if e["success"] else "failure")
    agg[key][0] += int(f.sum()); agg[key][1] += len(f)
    if e["source"] == "autonomous":
        t = task[e["task"]]
        if e["success"]:
            t[0] += int(f.sum()); t[1] += len(f)
        else:
            t[2] += int(f.sum()); t[3] += len(f)
        g = f[:150]
        early[key][0] += int(g.sum()); early[key][1] += len(g)
tot = sum(n for _, n in agg.values())
print("source/outcome           frames  share_of_all  positive_share")
for k in sorted(agg):
    p, n = agg[k]
    print(f"{k[0]:>17}/{k[1]:<8} {n:7d}  {n / tot:11.3f}  {p / n:13.3f}")
print("autonomous first 150 actor frames:", {f"{k[1]}": round(p / n, 3) for k, (p, n) in early.items()})
print("per task autonomous positive share  success | failure")
for t in sorted(task, key=lambda s: int(s[1:])):
    sp, sn, fp, fn = task[t]
    print(f"  {t:>3}: {sp / sn if sn else float('nan'):.3f} ({sn:6d}) | {fp / fn if fn else float('nan'):.3f} ({fn:6d})")
pos_total = sum(p for p, _ in agg.values())
print("composition of the positive-conditioned set:",
      {f"{k[0]}/{k[1]}": round(p / pos_total, 3) for k, (p, _) in sorted(agg.items())})
