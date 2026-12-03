"""Round05p: reuse Round04p image embeddings for unchanged episodes (CPU, no model).

Feature files are content-addressed by the physical identity of an episode (vla_features.binding),
so a kept C978 episode has the same file name in both caches. Each Round04p file that is complete
for the sealed Round05p record is hard-linked (no copy, no change to the Round04p file); only the
new P1 rollouts and their repairs are left for the GPU embedding step.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla_features as V  # noqa: E402  (the Round05p copy)

SRC = HERE.parent / "round-04p-paper/vla-features"
DEST = HERE / "vla-features"


def main():
    V.need(V.sha(V.CORPUS) == V.sealed_corpus_sha(), "corpus changed")
    V.need((HERE.parent / "round-04p-paper/vla-features.done").exists(), "Round04p features incomplete")
    episodes = json.loads(V.CORPUS.read_text())["episodes"]
    DEST.mkdir(exist_ok=True)
    linked = present = 0
    for e in episodes:
        dst = V.feature_path(DEST, e)
        if V.complete(dst, e):
            present += 1
            continue
        V.need(not dst.exists(), f"incomplete feature file {dst}")
        src = V.feature_path(SRC, e)
        if src.exists() and V.complete(src, e):
            os.link(src, dst)
            linked += 1
    missing = len(episodes) - linked - present
    print(json.dumps(dict(episodes=len(episodes), linked=linked, already_present=present, to_embed=missing)), flush=True)


if __name__ == "__main__":
    main()
