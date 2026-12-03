"""Round12-iter: reuse the Round11-iter feature files of every Round11-corpus episode (content-addressed, CPU).

Copy of round-11-iter/link_features.py with the source folder and the new-round tag changed. vla_features.feature_path()
names a feature file by the episode's physical identity; the Round11 rows are unchanged in the Round12-iter corpus apart
from `calibration` (not part of that identity). Each such file is symlinked into round-12-iter/vla-features after its
stored binding is checked; vla_features.py then embeds only the new round12 episodes (Round12 rollouts and corrections and
the aggregated Round07-vlm T3 rollouts). Never overwrites a file. TASK-390 2026-12-01 (Claude).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(HERE))
from vla_features import binding, feature_path, CORPUS, CORPUS_SHA, sha  # noqa: E402  (Round12-iter copy)

SOURCE = E / "round-11-iter/vla-features"


def main():
    if sha(CORPUS) != CORPUS_SHA:
        raise SystemExit("corpus changed")
    out = HERE / "vla-features"
    out.mkdir(exist_ok=True)
    linked = skipped = 0
    for e in json.loads(CORPUS.read_text())["episodes"]:
        if e.get("round") == "round12":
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
