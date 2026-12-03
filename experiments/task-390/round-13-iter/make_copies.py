"""Round13-iter copies of the Round12-iter label pipeline and of the VLM specialist actor (run once after build_corpus.py).

TASK-390 2026-12-02 (Claude, delegated). Usage: make_copies.py CORPUS_SHA [--check]
Each copy is its source (sha pinned) with only the replacements below; CORPUS_SHA (round-13-iter/corpus.json) is written in.
  vla_features.py, value_fit.py, smooth_labels.py, test_smooth_labels.py (round-12-iter copies): corpus sha; calibrators =
      the Round13 rollouts on T7 and T10, the Round12 rollouts on T3 and T9, R5 4040-4044 elsewhere; the label class gate on
      the trained tasks T7 and T10; record kinds round13iter. Critic, folds, Monte Carlo advantages (n_step 100000),
      60th-percentile threshold, zero floor and forced positives unchanged.
  actor_t10.py (round-07-vlm/actor_vlm.py): corpus/labels of this folder, task T10 (GPU 0, 4 workers), record names.
  actor_t7.py  (round-07-vlm/actor_vlm.py): corpus/labels of this folder, task T7, --num_workers=2 (it trains on GPU 1
      beside the GPU-0 T10 run), record names. Both: VLM language layers trainable, 2.12 passes, B0 init.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
R12_SHA = "be6d24acff73c4a35ad037d5d255a9f831d4244a5ffae80bced354c9fe452459"
R6_SHA = "07ae5b4190040f4c92e2da7d40ba391de3a64292a0a5e73b29d0cd84897b4dcc"
PINNED = {
    "vla_features.py": ("round-12-iter/vla_features.py", "e61c51d8fab929140c9eb019fa5046850164b7712b4fbc8e0b4b9bbb5fe38265"),
    "value_fit.py": ("round-12-iter/value_fit.py", "c93d39e58455685454a0b1266f0592e43c81e9f98b0c90fad177b6b92bcef52f"),
    "smooth_labels.py": ("round-12-iter/smooth_labels.py", "3c44fa1f783a9a0653947262f27149553e865f76655e5f709e1693649a0b12f0"),
    "test_smooth_labels.py": ("round-12-iter/test_smooth_labels.py", "ccdf36768096b486ae7c157e2d016e0e33260ede4caf2b87a8b8705e88bdd1a7"),
    "actor_t10.py": ("round-07-vlm/actor_vlm.py", "98bdf5b504d947eb2bfa2c223731b758e355d4b2cb6db4eb5f67fbc98d991df1"),
    "actor_t7.py": ("round-07-vlm/actor_vlm.py", "98bdf5b504d947eb2bfa2c223731b758e355d4b2cb6db4eb5f67fbc98d991df1"),
}
CAL_OLD = '("round12" if task in ("T3", "T9") else "round11")'
CAL_NEW = '("round13" if task in ("T7", "T10") else "round12")'
MSG_OLD = 'f"{task}: Round12-iter calibrators (Round12 rollouts on T3/T9, Round11 rollouts on T7/T10, R5 4040-4044 elsewhere)"'
MSG_NEW = 'f"{task}: Round13-iter calibrators (Round13 rollouts on T7/T10, Round12 rollouts on T3/T9, R5 4040-4044 elsewhere)"'


def head(name):
    return (f'"""Round12-iter copy of round-11-iter/{name} (round-12-iter/make_copies.py lists every change).\n',
            f'"""Round13-iter copy of round-12-iter/{name} (round-13-iter/make_copies.py lists every change).\n'
            f'Source text: Round12-iter copy of round-11-iter/{name} (round-12-iter/make_copies.py lists every change).\n', 1)


def actor(task, sha, workers):
    out = [
        ('"""Round06-spec copy of round-06-repeat/actor_from_base.py',
         f'"""Round13-iter copy of round-07-vlm/actor_vlm.py (round-13-iter/make_copies.py): {task}, VLM language layers trainable,\n'
         'Round13 corpus and labels. Source text: Round06-spec copy of round-06-repeat/actor_from_base.py', 1),
        ('CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 'CORPUS = HERE / "corpus.json"  # Round13-iter corpus\n', 1),
        (f'CORPUS_SHA = "{R6_SHA}"\n', f'CORPUS_SHA = "{sha}"\n', 1),
        ('default=E / "round-06-repeat/labels/value-labels.npz"', 'default=HERE / "labels/value-labels.npz"', 1),
        ('default=E / "round-06-repeat/labels/value-report.json"', 'default=HERE / "labels/value-report.json"', 1),
        ('p.add_argument("--task", choices=("T3", "T7", "T10"))', f'p.add_argument("--task", choices=("{task}",))', 1),
        ('kind="round07vlm-from-b0-recap-actor-v1", stage=f"round07vlm-{TASK}",', 'kind="round13iter-from-b0-recap-actor-v1", stage=f"round13iter-{TASK}",', 1),
        ('print("ROUND07VLM_ACTOR_PASS", TASK', 'print("ROUND13ITER_ACTOR_PASS", TASK', 1)]
    if workers != 4:
        out.append(('"--batch_size=16", "--num_workers=4",',
                    f'"--batch_size=16", "--num_workers={workers}",  # Round13-iter: GPU-1 run beside GPU 0\n               ', 1))
    return out


def edits(sha):
    r12 = (f'CORPUS_SHA = "{R12_SHA}"\n', f'CORPUS_SHA = "{sha}"\n', 1)
    labels = [(CAL_OLD, CAL_NEW, 1), (MSG_OLD, MSG_NEW, 1)]
    return {
        "vla_features.py": [head("vla_features.py"), r12],
        "value_fit.py": [head("value_fit.py"), r12, *labels,
                         ('kind="round12iter-vla-embedding-value-v1"', 'kind="round13iter-vla-embedding-value-v1"', 1)],
        "smooth_labels.py": [head("smooth_labels.py"), r12, *labels,
                             ('for t, c in calibration.items() if t in ("T3", "T9")),  # Round12-iter: only T3/T9 labels are used',
                              'for t, c in calibration.items() if t in ("T7", "T10")),  # Round13-iter: only T7/T10 labels are used', 1),
                             ('report = dict(kind="round12iter-labels-v1",', 'report = dict(kind="round13iter-labels-v1",', 1)],
        "test_smooth_labels.py": [
            ('Round12-iter copy of round-11-iter/test_smooth_labels.py: synthetic T3/T9 calibrators carry the round12 tag."""',
             'Round12-iter copy of round-11-iter/test_smooth_labels.py: synthetic T3/T9 calibrators carry the round12 tag.\n'
             'Round13-iter copy of round-12-iter/test_smooth_labels.py: synthetic T7/T10 calibrators carry the round13 tag."""', 1),
            ('round=("round12" if task in ("T3", "T9") else "round11") if task in ("T3", "T7", "T9", "T10") else None)',
             'round=("round13" if task in ("T7", "T10") else "round12") if task in ("T3", "T7", "T9", "T10") else None)', 1)],
        "actor_t10.py": actor("T10", sha, 4),
        "actor_t7.py": actor("T7", sha, 2),
    }


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name, corpus_sha):
    src, digest = PINNED[name]
    text = (E / src).read_text()
    if sha(text) != digest:
        raise SystemExit(f"{name}: source changed")
    for old, new, count in edits(corpus_sha)[name]:
        if text.count(old) != count:
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def main(corpus_sha, check=False):
    if len(corpus_sha) != 64:
        raise SystemExit("corpus sha256 required")
    record, out = HERE / "copies.json", {}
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
