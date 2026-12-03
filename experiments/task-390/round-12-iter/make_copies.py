"""Round12-iter copies of the Round11-iter label pipeline and of the VLM specialist actor (run once after build_corpus.py).

TASK-390 2026-12-01 (Claude, delegated). Usage: make_copies.py CORPUS_SHA [--check]
Each copy is its source (sha pinned) with only the replacements below; CORPUS_SHA (round-12-iter/corpus.json) is written in.
  vla_features.py, value_fit.py, smooth_labels.py, test_smooth_labels.py (round-11-iter copies): corpus sha; calibrators =
      the Round12 rollouts on T3 and T9, the Round11 rollouts on T7 and T10, R5 4040-4044 elsewhere; the label class gate
      on the trained tasks T3 and T9; record kinds round12iter. Critic, folds, Monte Carlo advantages (n_step 100000, the
      Round06 rule), 60th-percentile threshold, zero floor and forced positives unchanged.
  actor_t3.py (round-07-vlm/actor_vlm.py): corpus/labels of this folder, task T3 (GPU 0, 4 workers), record names.
  actor_t9.py (round-07-vlm/actor_vlm.py): corpus/labels of this folder, task T9, --num_workers=2 (it trains on GPU 1
      beside the GPU-0 T3 run), record names. Both: VLM language layers trainable, 2.12 passes, B0 init.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
R11_SHA = "6f67b2818f8a042c87d5f01118f9fd840d856e915aa80cd6919b7dd44e2c491b"
R6_SHA = "07ae5b4190040f4c92e2da7d40ba391de3a64292a0a5e73b29d0cd84897b4dcc"
PINNED = {
    "vla_features.py": ("round-11-iter/vla_features.py", "23f18f21819741d50f31b8f99a59e9186819c515f2e613b81542fd6b16701997"),
    "value_fit.py": ("round-11-iter/value_fit.py", "a444b2dc4384e1e9ea7d72a313f28a62f5453a1d67ecb6c5a67b85ec380995ac"),
    "smooth_labels.py": ("round-11-iter/smooth_labels.py", "9456e2632a010eadd67ce788c10d675b386a4d8bbaf4741146d63699a3b0d3c3"),
    "test_smooth_labels.py": ("round-11-iter/test_smooth_labels.py", "46f4fb1f6eb578eedef605cca63ba503e34b9b986339433644340dee03c201c6"),
    "actor_t3.py": ("round-07-vlm/actor_vlm.py", "98bdf5b504d947eb2bfa2c223731b758e355d4b2cb6db4eb5f67fbc98d991df1"),
    "actor_t9.py": ("round-07-vlm/actor_vlm.py", "98bdf5b504d947eb2bfa2c223731b758e355d4b2cb6db4eb5f67fbc98d991df1"),
}
CAL_OLD = '("round11" if task in ("T7", "T10") else "round06")'
CAL_NEW = '("round12" if task in ("T3", "T9") else "round11")'
BRANCH_OLD = 'if task in ("T3", "T7", "T10") else sorted('
BRANCH_NEW = 'if task in ("T3", "T7", "T9", "T10") else sorted('
MSG_OLD = 'f"{task}: Round11-iter calibrators (Round11 rollouts on T7/T10, Round06 B0 rollouts on T3, R5 4040-4044 elsewhere)"'
MSG_NEW = 'f"{task}: Round12-iter calibrators (Round12 rollouts on T3/T9, Round11 rollouts on T7/T10, R5 4040-4044 elsewhere)"'


def head(name):
    return (f'"""Round11-iter copy of round-08-t10/{name} (round-11-iter/make_copies.py lists every change).\n',
            f'"""Round12-iter copy of round-11-iter/{name} (round-12-iter/make_copies.py lists every change).\n'
            f'Source text: Round11-iter copy of round-08-t10/{name} (round-11-iter/make_copies.py lists every change).\n', 1)


def actor(task, sha, workers):
    out = [
        ('"""Round06-spec copy of round-06-repeat/actor_from_base.py',
         f'"""Round12-iter copy of round-07-vlm/actor_vlm.py (round-12-iter/make_copies.py): {task}, VLM language layers trainable,\n'
         'Round12 corpus and labels. Source text: Round06-spec copy of round-06-repeat/actor_from_base.py', 1),
        ('CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 'CORPUS = HERE / "corpus.json"  # Round12-iter corpus\n', 1),
        (f'CORPUS_SHA = "{R6_SHA}"\n', f'CORPUS_SHA = "{sha}"\n', 1),
        ('default=E / "round-06-repeat/labels/value-labels.npz"', 'default=HERE / "labels/value-labels.npz"', 1),
        ('default=E / "round-06-repeat/labels/value-report.json"', 'default=HERE / "labels/value-report.json"', 1),
        ('p.add_argument("--task", choices=("T3", "T7", "T10"))', f'p.add_argument("--task", choices=("{task}",))', 1),
        ('kind="round07vlm-from-b0-recap-actor-v1", stage=f"round07vlm-{TASK}",', 'kind="round12iter-from-b0-recap-actor-v1", stage=f"round12iter-{TASK}",', 1),
        ('print("ROUND07VLM_ACTOR_PASS", TASK', 'print("ROUND12ITER_ACTOR_PASS", TASK', 1)]
    if workers != 4:
        out.append(('"--batch_size=16", "--num_workers=4",',
                    f'"--batch_size=16", "--num_workers={workers}",  # Round12-iter: GPU-1 run beside GPU 0\n               ', 1))
    return out


def edits(sha):
    r11 = (f'CORPUS_SHA = "{R11_SHA}"\n', f'CORPUS_SHA = "{sha}"\n', 1)
    labels = [(CAL_OLD, CAL_NEW, 1), (BRANCH_OLD, BRANCH_NEW, 1), (MSG_OLD, MSG_NEW, 1)]
    return {
        "vla_features.py": [head("vla_features.py"), r11],
        "value_fit.py": [head("value_fit.py"), r11, *labels,
                         ('kind="round11iter-vla-embedding-value-v1"', 'kind="round12iter-vla-embedding-value-v1"', 1)],
        "smooth_labels.py": [head("smooth_labels.py"), r11, *labels,
                             ('for t, c in calibration.items() if t in ("T7", "T10")),  # Round11-iter: only T7/T10 labels are used',
                              'for t, c in calibration.items() if t in ("T3", "T9")),  # Round12-iter: only T3/T9 labels are used', 1),
                             ('report = dict(kind="round11iter-labels-v1",', 'report = dict(kind="round12iter-labels-v1",', 1)],
        "test_smooth_labels.py": [
            ('Round11-iter copy of round-08-t10/test_smooth_labels.py: synthetic T7/T10 calibrators carry the round11 tag."""',
             'Round11-iter copy of round-08-t10/test_smooth_labels.py: synthetic T7/T10 calibrators carry the round11 tag.\n'
             'Round12-iter copy of round-11-iter/test_smooth_labels.py: synthetic T3/T9 calibrators carry the round12 tag."""', 1),
            ('round=("round11" if task in ("T7", "T10") else "round06") if task in ("T3", "T7", "T10") else None)',
             'round=("round12" if task in ("T3", "T9") else "round11") if task in ("T3", "T7", "T9", "T10") else None)', 1)],
        "actor_t3.py": actor("T3", sha, 4),
        "actor_t9.py": actor("T9", sha, 2),
    }


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name, corpus_sha, root=E, pinned=True):
    src, digest = PINNED[name]
    text = (root / src).read_text() if root == E else (root / Path(src).name).read_text()
    if pinned and sha(text) != digest:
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
