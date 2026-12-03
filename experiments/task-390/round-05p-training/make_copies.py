"""One-off: write the Round05p copies of the Round04p critic/actor scripts (run once, before 05p).

Each copy is the Round04p file with only the replacements listed here (every old text must occur
exactly once). The Round04p sources are pinned by sha256 so a later edit there cannot leak in.
Changes: corpus = round-05p-training/corpus.json bound through corpus-seal.json (written once after
build_corpus.py), calibrators = the P1 TRAIN rollouts 4045-4049, no Round04 8x8 label diagnostic
(episode indices differ), the init stays round-04p-paper/init (smolvla_base weights, B0 config),
record kinds round05p. Training recipe, critic, threshold rule, sampling and gates are unchanged.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "round-04p-paper"
PINNED = {  # Round04p sources as run (actor 60,000 steps, checkpoints every 20,000; oracle forced positive)
    "vla_features.py": "520d74090d1ba5a9ebd008f99f1e1adb6244b5b1ad04077737832b4f87e9cbce",
    "value_fit.py": "6c0f990c20e02c0c27676d722485ed66f814da77223c1ec5091a92d40d92ad6b",
    "actor_from_base.py": "8144c2b5d51e702dd691dc34658785226c933ed7bf46bcfe4b30ce1348500618",
}

SEAL = '''

def sealed_corpus_sha():
    """sha256 of corpus.json, recorded once by run.bash right after build_corpus.py."""
    seal = json.loads((HERE / "corpus-seal.json").read_text())
    need(seal["kind"] == "round05p-corpus-seal-v1" and seal["corpus"] == str(CORPUS), "bad corpus seal")
    return seal["sha256"]
'''

EDITS = {
    "vla_features.py": [
        ('"""Round04p critic inputs: SmolVLA\'s own image embeddings instead of 8x8 pixels (paper item 2).',
         '"""Round05p critic inputs (copy of round-04p-paper/vla_features.py; only the corpus changes).\n\n'
         'Round04p text: SmolVLA\'s own image embeddings instead of 8x8 pixels (paper item 2).'),
        ('CORPUS = E / "round-04-training/corpus.json"\n'
         'CORPUS_SHA = "457e056ab6526afa4c7ae8a1aa787c3da5890636191931b3fcf463104d4ed54b"\n',
         'CORPUS = HERE / "corpus.json"\n'),
        ('def need(ok, message):\n    if not ok:\n        raise ValueError(message)\n',
         'def need(ok, message):\n    if not ok:\n        raise ValueError(message)\n' + SEAL),
        ('need(sha(CORPUS) == CORPUS_SHA, "corpus changed")',
         'need(sha(CORPUS) == sealed_corpus_sha(), "corpus changed")'),
    ],
    "value_fit.py": [
        ('"""Round04p critic and actor labels on the unchanged Round04 corpus C978 (CPU only).',
         '"""Round05p critic and actor labels on the capped cumulative corpus (copy of round-04p-paper/value_fit.py).\n\n'
         'Only the corpus (sealed round-05p-training/corpus.json), the calibrators (the P1 TRAIN rollouts\n'
         '4045-4049) and the record kind change; the Round04 8x8 label diagnostic is off (indices differ).\n'
         'Round04p text: critic and actor labels on the unchanged Round04 corpus C978 (CPU only).'),
        ('CORPUS = E / "round-04-training/corpus.json"\n'
         'CORPUS_SHA = "457e056ab6526afa4c7ae8a1aa787c3da5890636191931b3fcf463104d4ed54b"\n'
         'OLD_LABELS = E / "round-04-training/value/value-labels.npz"\n',
         'CORPUS = HERE / "corpus.json"\n'
         'OLD_LABELS = None  # Round04 labels are indexed by C978 episode numbers\n'),
        ('SEEDS = tuple(range(4040, 4045))', 'SEEDS = tuple(range(4045, 4050))'),
        ('def need(ok, message):\n    if not ok:\n        raise ValueError(message)\n',
         'def need(ok, message):\n    if not ok:\n        raise ValueError(message)\n' + SEAL),
        ('need(sha(corpus_path) == CORPUS_SHA, "corpus changed")',
         'need(sha(corpus_path) == sealed_corpus_sha(), "corpus changed")'),
        ('f"{task}: calibrators must be R5 4040-4044"', 'f"{task}: calibrators must be P1 4045-4049"'),
        ('kind="round04p-vla-embedding-value-v1"', 'kind="round05p-vla-embedding-value-v1"'),
    ],
    "actor_from_base.py": [
        ('"""Round04p actor: RECAP from the pre-trained checkpoint on all data (paper items 5 and 7).',
         '"""Round05p actor (copy of round-04p-paper/actor_from_base.py; corpus, labels and kinds change).\n\n'
         'Same init (round-04p-paper/init: smolvla_base weights with B0 config/normalizer), same recipe\n'
         '(60,000 steps), on the sealed capped corpus round-05p-training/corpus.json.\n'
         'Round04p text: RECAP from the pre-trained checkpoint on all data (paper items 5 and 7).'),
        ('CORPUS = E / "round-04-training/corpus.json"\n'
         'CORPUS_SHA = "457e056ab6526afa4c7ae8a1aa787c3da5890636191931b3fcf463104d4ed54b"\n',
         'CORPUS = HERE / "corpus.json"\n'),
        ('INIT = HERE / "init/pretrained_model"', 'INIT = E / "round-04p-paper/init/pretrained_model"'),
        ('def need(ok, message):\n    if not ok:\n        raise ValueError(message)\n',
         'def need(ok, message):\n    if not ok:\n        raise ValueError(message)\n' + SEAL),
        ('need(sha(CORPUS) == CORPUS_SHA and sha(INIT / "model.safetensors") == BASE_SHA, "pinned inputs changed")',
         'CORPUS_SHA = sealed_corpus_sha()\n'
         '    need(sha(CORPUS) == CORPUS_SHA and sha(INIT / "model.safetensors") == BASE_SHA, "pinned inputs changed")'),
        ('"require passing hash-bound Round04p critic labels"', '"require passing hash-bound Round05p critic labels"'),
        ('kind="round04p-from-base-recap-actor-v1", stage="round04p"', 'kind="round05p-from-base-recap-actor-v1", stage="round05p"'),
        ('print("ROUND04P_ACTOR_PASS"', 'print("ROUND05P_ACTOR_PASS"'),
    ],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for name, edits in EDITS.items():
        src = SRC / name
        if sha(src) != PINNED[name]:
            raise SystemExit(f"{name}: Round04p source changed")
        text = src.read_text()
        for old, new in edits:
            if text.count(old) != 1:
                raise SystemExit(f"{name}: expected one occurrence of {old[:60]!r}, found {text.count(old)}")
            text = text.replace(old, new)
        dest = HERE / name
        if dest.exists():
            raise SystemExit(f"{dest} exists")
        dest.write_text(text)
        print(name, "from", sha(src), "->", sha(dest))


if __name__ == "__main__":
    sys.exit(main())
