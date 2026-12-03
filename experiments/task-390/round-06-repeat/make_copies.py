"""Round06 copies of the Round04p/04q/04r learning and evaluation files (run once after build_corpus.py).

Usage: make_copies.py CORPUS_SHA [--check]
Each copy is its source with only the replacements below (old text, new text, expected count); the sources
are pinned by sha256 and CORPUS_SHA (round-06-repeat/corpus.json) is written into the copies.
  vla_features.py   (round-04p-paper)  corpus path/sha
  value_fit.py      (round-04p-paper)  corpus path/sha; calibrators = the new B0 rollouts for T3/T7/T10 and
                                       R5 4040-4044 elsewhere; viable = critic gates only (out-of-fold beats
                                       task constants, legal support; its 50-step label gates are reported,
                                       the label gates of smooth_labels.py decide); no Round04 comparison
  smooth_labels.py  (round-04q-smooth) corpus path/sha; inputs = the Round06 critic, bound by its report;
                                       same calibrator rule; --n-step 50|100000 (chosen before the labels by
                                       the TRAIN-only action-information rule in run.bash); the reproduction
                                       gate reproduces the Round06 critic's own 50-step labels
  test_smooth_labels.py (round-04q-smooth) synthetic T3/T7/T10 calibrators tagged round06
  actor_from_base.py (round-04r-mc)    corpus path/sha, record names, STEPS = B0's 2.12 passes over the eligible frames
  arms.py, report.py, eval.bash (round-04r-mc)  candidate names round6
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
OLD_CORPUS = 'CORPUS = E / "round-04-training/corpus.json"\nCORPUS_SHA = "457e056ab6526afa4c7ae8a1aa787c3da5890636191931b3fcf463104d4ed54b"\n'
PINNED = {
    "vla_features.py": ("round-04p-paper", "520d74090d1ba5a9ebd008f99f1e1adb6244b5b1ad04077737832b4f87e9cbce"),
    "value_fit.py": ("round-04p-paper", "6c0f990c20e02c0c27676d722485ed66f814da77223c1ec5091a92d40d92ad6b"),
    "smooth_labels.py": ("round-04q-smooth", "687fe9df40403437b65a05e794240b931e4ce910f720f0e1f60c141221ff96c8"),
    "test_smooth_labels.py": ("round-04q-smooth", "539ba2601fe072cdf0034bc43174e1e2bf8a19bdab4ac64b23eff8f8119c7eea"),
    "actor_from_base.py": ("round-04r-mc", "f9e978bd7f851c5317a52729d0e1e50db705745ac0a75648033a28892e27d056"),
    "arms.py": ("round-04r-mc", "956947f6404ac8aa47c694f740a9d82028575422eae5c337ebb965365f1369a0"),
    "report.py": ("round-04r-mc", "b86a2934b852b0c998bfe6ec149a11c7fd83280dfd7e21c75bdc3f5adc74529d"),
    "eval.bash": ("round-04r-mc", "0c48eb5ae1b8f699abe9d88b771241b62230b4360ca9bfb9d55dabae6f1887cb"),
}
CAL_OLD = '        need(sorted(e["seed"] for e in selected) == list(SEEDS), f"{task}: calibrators must be R5 4040-4044")\n'
CAL_NEW = ('        need(selected and (all(e.get("round") == "round06" and e["source"] == "autonomous" for e in selected)\n'
           '                           if task in ("T3", "T7", "T10") else sorted(e["seed"] for e in selected) == list(SEEDS)),\n'
           '             f"{task}: Round06 calibrators (new B0 rollouts on T3/T7/T10, R5 4040-4044 elsewhere)")\n')


def head(old, src):
    return (old, old[:3] + f"Round06 copy of {src} (round-06-repeat/make_copies.py lists every change).\n"
            + "Source text: " + old[3:], 1)


def actor_steps(corpus_sha):
    """B0's passes over its data (25,000 x 16 / 188,466 oracle frames = 2.122), the rule that gave Round04p its
    60,000 steps on C978, applied to the Round06 eligible actor frames; rounded to 1,000 (fixed 2026-11-30 03:30,
    before any Round06 training)."""
    path = HERE / "corpus.json"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != corpus_sha:
        return 60000, None  # dry render without the real corpus
    frames = 0
    for e in json.loads(path.read_text())["episodes"]:
        if e["source"] in ("oracle", "autonomous") or (e["source"] == "scripted_recovery"
                                                         and e.get("correction_verified") is True and e.get("success") is True):
            frames += e["preterminal_actions"] - e["actor_start"]
    return int(round(25000 * 16 / 188466 * frames / 16 / 1000) * 1000), frames


def edits(corpus_sha):
    corpus = f'CORPUS = HERE / "corpus.json"\nCORPUS_SHA = "{corpus_sha}"\n'
    steps, frames = actor_steps(corpus_sha)
    return {
        "vla_features.py": [
            head('"""Round04p critic inputs: SmolVLA\'s own image embeddings instead of 8x8 pixels (paper item 2).', "round-04p-paper/vla_features.py"),
            (OLD_CORPUS, corpus, 1),
        ],
        "value_fit.py": [
            head('"""Round04p critic and actor labels on the unchanged Round04 corpus C978 (CPU only).', "round-04p-paper/value_fit.py"),
            (OLD_CORPUS, corpus, 1),
            ("def fit(updates=1600, cache=CACHE, out=OUT, corpus_path=CORPUS, check_sha=True, old_labels=OLD_LABELS):",
             "def fit(updates=1600, cache=CACHE, out=OUT, corpus_path=CORPUS, check_sha=True, old_labels=None):", 1),
            (CAL_OLD, CAL_NEW, 1),
            ("    viable = all(checks.values())\n",
             "    viable = checks[\"oof_beats_task_constants\"] and checks[\"legal_support\"]  # Round06: critic gates only\n", 1),
            ('kind="round04p-vla-embedding-value-v1"', 'kind="round06-vla-embedding-value-v1"', 1),
        ],
        "smooth_labels.py": [
            head('"""Round04q actor labels: the Round04p critic\'s values, smoothed in time, with exact zero advantages (CPU).', "round-04q-smooth/smooth_labels.py"),
            (OLD_CORPUS + 'SOURCE_LABELS = E / "round-04p-paper/value/value-labels.npz"\n'
             'SOURCE_LABELS_SHA = "870d46001ee5394c622aa3460cade599abc2b3a121e607d5b1c40acff9a4800d"\n'
             'SOURCE_REPORT = E / "round-04p-paper/value/value-report.json"\n'
             'SOURCE_REPORT_SHA = "b32cc330a9e9ea71fae54ec3d03af58bd94beef5f274818fdd2b8c993fadd5a6"\n',
             corpus + 'SOURCE_LABELS = HERE / "value/value-labels.npz"  # Round06 critic; bound through its report\n'
             'SOURCE_REPORT = HERE / "value/value-report.json"\n', 1),
            ("def label(episodes, source, window=WINDOW, zero=ZERO, floor=True):",
             "def label(episodes, source, window=WINDOW, zero=ZERO, floor=True, n_step=None):", 1),
            ('a = terminal_advantages(values[i], e["preterminal_actions"], e["horizon"], e["success"], N_STEP)',
             'a = terminal_advantages(values[i], e["preterminal_actions"], e["horizon"], e["success"],\n'
             '                                N_STEP if n_step is None else n_step)', 1),
            (CAL_OLD, CAL_NEW, 1),
            ('        need(sha(corpus_path) == CORPUS_SHA and sha(source_path) == SOURCE_LABELS_SHA\n'
             '             and sha(SOURCE_REPORT) == SOURCE_REPORT_SHA, "pinned inputs changed")',
             '        critic = json.loads(SOURCE_REPORT.read_text())\n'
             '        need(sha(corpus_path) == CORPUS_SHA and critic["viable"] is True and critic["manifest_sha256"] == CORPUS_SHA\n'
             '             and critic["labels_sha256"] == sha(source_path), "pinned inputs changed")', 1),
            ("    old, *_ = label(es, source, window=1, zero=0, floor=False)\n",
             "    old, *_ = label(es, source, window=1, zero=0, floor=False, n_step=50)  # the critic's own 50-step labels\n", 1),
            ('report = dict(kind="round04q-smoothed-labels-v1",', 'report = dict(kind="round06-labels-v1",', 1),
            ('    p.add_argument("--out", type=Path, default=OUT)\n    build(out=p.parse_args().out)\n',
             '    p.add_argument("--out", type=Path, default=OUT)\n'
             '    p.add_argument("--n-step", type=int, choices=(50, 100_000), required=True)\n'
             '    args = p.parse_args()\n'
             '    N_STEP = args.n_step  # Round06: chosen before the labels (run.bash)\n'
             '    build(out=args.out)\n', 1),
        ],
        "test_smooth_labels.py": [
            ('"""Synthetic checks for smooth_labels.py (CPU, no corpus): smoothing, exact zeros, zero floor, runs."""',
             '"""Synthetic checks for smooth_labels.py (CPU, no corpus): smoothing, exact zeros, zero floor, runs.\n\n'
             'Round06 copy of round-04q-smooth/test_smooth_labels.py (synthetic T3/T7/T10 calibrators carry the round06 tag)."""', 1),
            ('                calibration=calibration, source=source, actor_start=0)',
             '                calibration=calibration, source=source, actor_start=0,\n'
             '                round="round06" if task in ("T3", "T7", "T10") else None)', 1),
        ],
        "actor_from_base.py": [
            head('"""Round04r actor (copy of round-04q-smooth/actor_from_base.py; only the labels and record names change).', "round-04r-mc/actor_from_base.py"),
            (OLD_CORPUS, corpus, 1),
            ('"require passing hash-bound Round04r labels"', '"require passing hash-bound Round06 labels"', 1),
            ('kind="round04r-from-base-recap-actor-v1", stage="round04r"', 'kind="round06-from-base-recap-actor-v1", stage="round06"', 1),
            ('print("ROUND04R_ACTOR_PASS"', 'print("ROUND06_ACTOR_PASS"', 1),
            ("STEPS, WARMUP, LR, DECAY_LR, DROPOUT = 60000, 1000, 1e-4, 2.5e-6, .3\n",
             f"STEPS, WARMUP, LR, DECAY_LR, DROPOUT = {steps}, 1000, 1e-4, 2.5e-6, .3"
             f"  # Round06: B0's 2.12 passes over {frames} eligible actor frames\n", 1),
        ],
        "arms.py": [
            head('"""Round04r evaluation populations (copy of round-04q-smooth/arms.py; only the candidate names change).', "round-04r-mc/arms.py"),
            ('"eval-round4r-development-candidate"', '"eval-round6-development-candidate"', 1),
            ('"eval-round4r-confirmation-candidate"', '"eval-round6-confirmation-candidate"', 1),
        ],
        "report.py": [
            head('"""Round04r (copy of round-04q-smooth/report.py).', "round-04r-mc/report.py"),
            ('kind=f"round04r-{phase}-report-v1"', 'kind=f"round06-{phase}-report-v1"', 1),
        ],
        "eval.bash": [
            ("# Round04r (copy of round-04q-smooth/eval.bash; candidate names change).",
             "# Round06 copy of round-04r-mc/eval.bash (candidate names change).\n# Source text: Round04r (copy of round-04q-smooth/eval.bash; candidate names change).", 1),
            ('label="eval-round4r-$phase-candidate-$task"', 'label="eval-round6-$phase-candidate-$task"', 1),
        ],
    }


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name, corpus_sha):
    folder, pinned = PINNED[name]
    text = (E / folder / name).read_text()
    if sha(text) != pinned:
        raise SystemExit(f"{name}: source changed")
    for old, new, count in edits(corpus_sha)[name]:
        if text.count(old) != count:
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def main(corpus_sha, check=False):
    if len(corpus_sha) != 64:
        raise SystemExit("corpus sha256 required")
    record = HERE / "copies.json"
    out = {}
    for name in PINNED:
        text = render(name, corpus_sha)
        path = HERE / name
        if check:
            if path.read_text() != text:
                raise SystemExit(f"{name}: copy differs from its regeneration")
        else:
            if path.exists():
                raise SystemExit(f"{path}: already written")
            path.write_text(text)
            if name.endswith(".bash"):
                path.chmod(0o755)
        out[name] = sha(text)
    doc = dict(corpus_sha256=corpus_sha, copies=out)
    if check:
        if json.loads(record.read_text()) != doc:
            raise SystemExit("copies.json differs")
    else:
        record.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] == ["--check"])
