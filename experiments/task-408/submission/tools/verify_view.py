"""Check the selected task/episode/frame budget of a LeRobot dataset."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

root, course_tasks = map(Path, sys.argv[1:])
info = json.loads((root / "meta/info.json").read_text())
required = {"total_episodes": 500, "total_frames": 188466, "total_tasks": 10, "fps": 15}
if any(info[key] != value for key, value in required.items()):
    raise SystemExit(f"Unexpected dataset: {dict((k, info[k]) for k in required)}; expected {required}")

import pyarrow.parquet as pq

with course_tasks.open(encoding="utf-8-sig") as f:
    names = {r["Language Instruction"]: r["Task"] for r in csv.DictReader(f)}
ordered = []
sources = sorted((root / "meta/episodes").rglob("*.parquet"))
for file in sources:
    for row in pq.read_table(file, columns=["episode_index", "tasks"]).to_pylist():
        if len(row["tasks"]) != 1:
            raise SystemExit(f"Multiple task labels in episode {row['episode_index']}")
        ordered.append((row["episode_index"], names[row["tasks"][0]]))
expected = [(i, f"T{i // 50 + 1}") for i in range(500)]
if sorted(ordered) != expected:
    raise SystemExit(f"Invalid task/episode counts or indices: {Counter(t for _, t in ordered)}")
print(f"OK: 50/task, 500 episodes, {info['total_frames']} frames, {info['fps']} fps")
