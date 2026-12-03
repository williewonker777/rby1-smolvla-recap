"""Round06-N50 control: Round06 with the paper's post-training advantage (N = 50 lookahead) instead of Monte Carlo.

TASK-390 2026-11-30 (Claude; the user asked for this control on the other GPU). pi*0.6 App. A-F: "During
post-training, we estimate the advantage function using" the N-step estimate, "We use N=50 lookahead";
N = T ("a higher variance estimate") is its pre-training choice, which Round06 used after its TRAIN-only
action-information rule. Everything else is Round06's: corpus round-06-repeat/corpus.json, its critic
(round-06-repeat/value), smoothing, zero snap/floor, calibrators, forcing, init, recipe and 83,000 steps,
evaluation populations and criteria. Run differences: the actor trains on the RTX 5070 (GPU 1, its own meter
scope) with 2 data-loader workers instead of 4, because a second 4-worker run would not fit in host RAM next
to the Round06 run (each worker holds about 3.2 GB of private memory). The sample order comes from the
seeded sampler; only the per-worker dropout draws differ.
Each copy is the Round06 file with only the replacements below; the Round06 copies are pinned by sha256.
Usage: make_copies.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-repeat"
PINNED = {
    "smooth_labels.py": "efe8943573662bdb4a5dbd9746996e383224ccf5e0bfed502d33b074683a7ebd",
    "test_smooth_labels.py": "a79e429118cc1d21a7cae0f08b05a3f9ddaf776558c49a9270fea510b9fb10d4",
    "actor_from_base.py": "32cfae30bae802d84ea85cc87a803ca3ef129b32076cd0600369103e6cd96fd8",
    "arms.py": "f04c2e836c528f8827241ffefbd37a6910bae21737db1e2479486057b384946c",
    "report.py": "58dcd703e97a09570d963bcb0a9b4bf13d2cb3f9ce98e4a2b6ebddf37d51b83f",
    "eval.bash": "2fee43d606258577626b43868ad538995d20ed116d846c3e385884ab9b37bc96",
}
NOTE = "Round06-N50 copy of round-06-repeat/{f} (round-06-n50/make_copies.py lists every change).\n"


def head(old, name):
    return (old, old[:3] + NOTE.format(f=name) + "Source text: " + old[3:], 1)


EDITS = {
    "smooth_labels.py": [
        head('"""Round06 copy of round-04q-smooth/smooth_labels.py', "smooth_labels.py"),
        ('CORPUS = HERE / "corpus.json"\n', 'CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 1),
        ('SOURCE_LABELS = HERE / "value/value-labels.npz"  # Round06 critic; bound through its report\n'
         'SOURCE_REPORT = HERE / "value/value-report.json"\n',
         'SOURCE_LABELS = E / "round-06-repeat/value/value-labels.npz"  # Round06 critic, unchanged; bound through its report\n'
         'SOURCE_REPORT = E / "round-06-repeat/value/value-report.json"\n', 1),
        ('report = dict(kind="round06-labels-v1",', 'report = dict(kind="round06n50-labels-v1",', 1),
    ],
    "test_smooth_labels.py": [
        ('"""Synthetic checks for smooth_labels.py', '"""Round06-N50 copy (unchanged checks). Synthetic checks for smooth_labels.py', 1),
    ],
    "actor_from_base.py": [
        head('"""Round06 copy of round-04r-mc/actor_from_base.py', "actor_from_base.py"),
        ('CORPUS = HERE / "corpus.json"\n', 'CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 1),
        ('"require passing hash-bound Round06 labels"', '"require passing hash-bound Round06-N50 labels"', 1),
        ('"--batch_size=16", "--num_workers=4",', '"--batch_size=16", "--num_workers=2",  # Round06-N50: 2 workers (host RAM)', 1),
        ('kind="round06-from-base-recap-actor-v1", stage="round06"', 'kind="round06n50-from-base-recap-actor-v1", stage="round06n50"', 1),
        ('print("ROUND06_ACTOR_PASS"', 'print("ROUND06N50_ACTOR_PASS"', 1),
    ],
    "arms.py": [
        head('"""Round06 copy of round-04r-mc/arms.py', "arms.py"),
        ('"eval-round6-development-candidate"', '"eval-round6n50-development-candidate"', 1),
        ('"eval-round6-confirmation-candidate"', '"eval-round6n50-confirmation-candidate"', 1),
    ],
    "report.py": [
        head('"""Round06 copy of round-04r-mc/report.py', "report.py"),
        ('kind=f"round06-{phase}-report-v1"', 'kind=f"round06n50-{phase}-report-v1"', 1),
    ],
    "eval.bash": [
        ("# Round06 copy of round-04r-mc/eval.bash (candidate names change).",
         "# Round06-N50 copy of round-06-repeat/eval.bash (candidate names change).\n# Source text: Round06 copy of round-04r-mc/eval.bash (candidate names change).", 1),
        ('label="eval-round6-$phase-candidate-$task"', 'label="eval-round6n50-$phase-candidate-$task"', 1),
    ],
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name):
    text = (SRC / name).read_text()
    if sha(text) != PINNED[name]:
        raise SystemExit(f"{name}: Round06 source changed")
    for old, new, count in EDITS[name]:
        if text.count(old) != count:
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def main(check=False):
    for name in PINNED:
        text = render(name)
        out = HERE / name
        if check:
            if out.read_text() != text:
                raise SystemExit(f"{name}: copy differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{out}: already written")
            out.write_text(text)
            if name.endswith(".bash"):
                out.chmod(0o755)
        print(name, sha(text))


if __name__ == "__main__":
    main(check=sys.argv[1:] == ["--check"])
