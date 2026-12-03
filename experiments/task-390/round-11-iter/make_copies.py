"""Round11-iter copies of the Round08-T10 label pipeline and of the VLM specialist actors (run once after build_corpus.py).

TASK-390 2026-12-01 (Claude, delegated). Usage: make_copies.py CORPUS_SHA [--check]
Each copy is its source (sha pinned) with only the replacements below; CORPUS_SHA (round-11-iter/corpus.json) is written in.
  vla_features.py, value_fit.py, smooth_labels.py, test_smooth_labels.py (round-08-t10 copies): corpus sha; calibrators =
      the Round11 rollouts on T7 and T10, the Round06 B0 rollouts on T3, R5 4040-4044 elsewhere; the label class gate on the
      trained tasks T7 and T10; record kinds round11iter. Critic, folds, Monte Carlo advantages (n_step 100000, the Round06
      rule), 60th-percentile threshold, zero floor and forced positives unchanged.
  actor_t7.py  (round-07-vlm/actor_vlm.py): corpus/labels of this folder, task T7, --num_workers=2 (it trains on GPU 1
      beside the GPU-0 T10 run), record names. VLM language layers trainable, 2.12 passes, B0 init.
  actor_t10.py (round-09-vlm/actor_t10.py): corpus/labels of this folder, record names.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
R8_SHA = "d8189a1948e6c93d47a1cd2d24c60f1ef12a8078a0a6d06b7ddaf9c3e11acdce"
R6_SHA = "07ae5b4190040f4c92e2da7d40ba391de3a64292a0a5e73b29d0cd84897b4dcc"
PINNED = {
    "vla_features.py": ("round-08-t10/vla_features.py", "25d0a51c2a293803e194d4ae2ab8f5ee29e90c53f423dbac41e8682852b7c51e"),
    "value_fit.py": ("round-08-t10/value_fit.py", "11c65cf65521f309351a2994cffaa6aa8707ce6fbe45d6e41a93dec10bf64082"),
    "smooth_labels.py": ("round-08-t10/smooth_labels.py", "0d73fa9ce315f9cc7d7772cc52c39467e073cf5b0848748d8ade56c31def6acc"),
    "test_smooth_labels.py": ("round-08-t10/test_smooth_labels.py", "bf02c59618c7ae81513edb6dd0320d641a5511b5ec26c4951d59b42c842221e2"),
    "actor_t7.py": ("round-07-vlm/actor_vlm.py", "98bdf5b504d947eb2bfa2c223731b758e355d4b2cb6db4eb5f67fbc98d991df1"),
    "actor_t10.py": ("round-09-vlm/actor_t10.py", "13c8ceae1ea45969242e8a013e101b4b20bade3fbcf2f6c2ed746daf875a891e"),
}
CAL_OLD = '("round08" if task == "T10" else "round06")'
CAL_NEW = '("round11" if task in ("T7", "T10") else "round06")'
MSG_OLD = 'f"{task}: Round08-T10 calibrators (T10 specialist rollouts, Round06 B0 rollouts on T3/T7, R5 4040-4044 elsewhere)"'
MSG_NEW = 'f"{task}: Round11-iter calibrators (Round11 rollouts on T7/T10, Round06 B0 rollouts on T3, R5 4040-4044 elsewhere)"'


def head(name):
    return ('"""Round08-T10 copy of ', f'"""Round11-iter copy of round-08-t10/{name} (round-11-iter/make_copies.py lists every change).\n'
            'Source text: Round08-T10 copy of ', 1)


def edits(sha):
    r8 = (f'CORPUS_SHA = "{R8_SHA}"\n', f'CORPUS_SHA = "{sha}"\n', 1)
    return {
        "vla_features.py": [head("vla_features.py"), r8],
        "value_fit.py": [head("value_fit.py"), r8, (CAL_OLD, CAL_NEW, 1), (MSG_OLD, MSG_NEW, 1),
                         ('kind="round08t10-vla-embedding-value-v1"', 'kind="round11iter-vla-embedding-value-v1"', 1)],
        "smooth_labels.py": [head("smooth_labels.py"), r8, (CAL_OLD, CAL_NEW, 1), (MSG_OLD, MSG_NEW, 1),
                             ('for t, c in calibration.items() if t == "T10"),  # Round08-T10: only T10 labels are used',
                              'for t, c in calibration.items() if t in ("T7", "T10")),  # Round11-iter: only T7/T10 labels are used', 1),
                             ('report = dict(kind="round08t10-labels-v1",', 'report = dict(kind="round11iter-labels-v1",', 1)],
        "test_smooth_labels.py": [
            ('Round08-T10 copy of round-06-repeat/test_smooth_labels.py: synthetic T10 calibrators carry the round08 tag."""',
             'Round08-T10 copy of round-06-repeat/test_smooth_labels.py: synthetic T10 calibrators carry the round08 tag.\n'
             'Round11-iter copy of round-08-t10/test_smooth_labels.py: synthetic T7/T10 calibrators carry the round11 tag."""', 1),
            ('round=("round08" if task == "T10" else "round06")', 'round=("round11" if task in ("T7", "T10") else "round06")', 1)],
        "actor_t7.py": [
            ('"""Round06-spec copy of round-06-repeat/actor_from_base.py',
             '"""Round11-iter copy of round-07-vlm/actor_vlm.py (round-11-iter/make_copies.py): T7, VLM language layers trainable,\n'
             'Round11 corpus and labels. Source text: Round06-spec copy of round-06-repeat/actor_from_base.py', 1),
            ('CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 'CORPUS = HERE / "corpus.json"  # Round11-iter corpus\n', 1),
            (f'CORPUS_SHA = "{R6_SHA}"\n', f'CORPUS_SHA = "{sha}"\n', 1),
            ('default=E / "round-06-repeat/labels/value-labels.npz"', 'default=HERE / "labels/value-labels.npz"', 1),
            ('default=E / "round-06-repeat/labels/value-report.json"', 'default=HERE / "labels/value-report.json"', 1),
            ('"--batch_size=16", "--num_workers=4",', '"--batch_size=16", "--num_workers=2",  # Round11-iter: GPU-1 run beside GPU 0\n               ', 1),
            ('p.add_argument("--task", choices=("T3", "T7", "T10"))', 'p.add_argument("--task", choices=("T7",))', 1),
            ('kind="round07vlm-from-b0-recap-actor-v1", stage=f"round07vlm-{TASK}",', 'kind="round11iter-from-b0-recap-actor-v1", stage=f"round11iter-{TASK}",', 1),
            ('print("ROUND07VLM_ACTOR_PASS", TASK', 'print("ROUND11ITER_ACTOR_PASS", TASK', 1)],
        "actor_t10.py": [
            ('"""Round09-vlm copy of round-08-t10/actor_specialist.py',
             '"""Round11-iter copy of round-09-vlm/actor_t10.py (round-11-iter/make_copies.py): Round11 corpus and labels.\n'
             'Source text: Round09-vlm copy of round-08-t10/actor_specialist.py', 1),
            ('CORPUS = E / "round-08-t10/corpus.json"  # Round08-T10 corpus\n', 'CORPUS = HERE / "corpus.json"  # Round11-iter corpus\n', 1),
            r8,
            ('default=E / "round-08-t10/labels/value-labels.npz"', 'default=HERE / "labels/value-labels.npz"', 1),
            ('default=E / "round-08-t10/labels/value-report.json"', 'default=HERE / "labels/value-report.json"', 1),
            ('kind="round09vlm-from-b0-recap-actor-v1", stage=f"round09vlm-{TASK}",', 'kind="round11iter-from-b0-recap-actor-v1", stage=f"round11iter-{TASK}",', 1),
            ('print("ROUND09VLM_ACTOR_PASS", TASK', 'print("ROUND11ITER_ACTOR_PASS", TASK', 1)],
    }


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name, corpus_sha):
    src, pinned = PINNED[name]
    text = (E / src).read_text()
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
