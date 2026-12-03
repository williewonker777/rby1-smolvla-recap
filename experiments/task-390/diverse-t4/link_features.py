"""Diverse-T4: reuse the Round13b-T4 feature files of every Round13b-corpus episode (content-addressed, CPU).

Copy of round-13b-t4/link_features.py with the source folder and the new-round tag changed. vla_features.feature_path() names
a feature file by the episode's physical identity; the Round13b rows are unchanged in the diverse-T4 corpus. Each such file
is symlinked (to its final target) into diverse-t4/vla-features after its stored binding is checked; vla_features.py then
embeds only the new diverse rollouts. Never overwrites a file. TASK-390 2026-12-03 (Claude).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(HERE))
from vla_features import binding, feature_path, CORPUS, CORPUS_SHA, sha  # noqa: E402  (diverse-T4 copy)

SOURCE = E / "round-13b-t4/vla-features"


def main():
    if sha(CORPUS) != CORPUS_SHA:
        raise SystemExit("corpus changed")
    out = HERE / "vla-features"
    out.mkdir(exist_ok=True)
    linked = skipped = 0
    for e in json.loads(CORPUS.read_text())["episodes"]:
        if e.get("round") == "diverse":
            continue
        src, dst = feature_path(SOURCE, e), feature_path(out, e)
        if dst.exists():
            skipped += 1
            continue
        with np.load(src, allow_pickle=False) as z:
            if str(z["binding"]) != binding(e):
                raise SystemExit(f"binding mismatch {e['episode_index']}")
        dst.symlink_to(src.resolve())
        linked += 1
    print("LINKED", linked, "SKIPPED", skipped, flush=True)


if __name__ == "__main__":
    main()
