"""Round08-T10: reuse the Round06 feature files of every Round06-corpus episode (content-addressed, CPU).

vla_features.feature_path() names a feature file by the episode's physical identity; the Round06 rows are unchanged in
the Round08-T10 corpus apart from `calibration` (not part of that identity). Each such file is symlinked into
round-08-t10/vla-features after its stored binding is checked; vla_features.py then embeds only the new round08
episodes. Never overwrites a file. TASK-390 2026-12-01 (Claude).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(HERE))
from vla_features import binding, feature_path, CORPUS, CORPUS_SHA, sha  # noqa: E402  (Round08-T10 copy)

SOURCE = E / "round-06-repeat/vla-features"


def main():
    if sha(CORPUS) != CORPUS_SHA:
        raise SystemExit("corpus changed")
    out = HERE / "vla-features"
    out.mkdir(exist_ok=True)
    linked = skipped = 0
    for e in json.loads(CORPUS.read_text())["episodes"]:
        if e.get("round") == "round08":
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
