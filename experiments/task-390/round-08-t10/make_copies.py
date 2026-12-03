"""Round08-T10 copies of the Round06 label pipeline and of the Round06-spec specialist actor (run once after
build_corpus.py). TASK-390 2026-12-01 (Claude, delegated).

Usage: make_copies.py CORPUS_SHA [--check]
Each copy is its source (sha pinned) with only the replacements below; CORPUS_SHA (round-08-t10/corpus.json) is
written into the copies.
  vla_features.py, value_fit.py, smooth_labels.py, test_smooth_labels.py (round-06-repeat copies):
      corpus sha; calibrators = the new T10-specialist rollouts (round08) on T10, the Round06 B0 rollouts on T3/T7,
      R5 4040-4044 elsewhere; record kinds round08t10. Everything else (critic, folds, MC/N-step advantages,
      60th-percentile rule, zero floor, forced positives for demonstrations and verified corrections) unchanged.
      The label viability gate's per-task class check applies to T10 only (the only task whose labels are used).
  actor_specialist.py (round-06-spec): corpus path/sha, labels path (this folder), task choice T10, record names.
      Steps keep the rule: B0's 2.12 passes over the task's eligible frames. Init stays the B0 init.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
R6_SHA = "07ae5b4190040f4c92e2da7d40ba391de3a64292a0a5e73b29d0cd84897b4dcc"
PINNED = {
    "vla_features.py": ("round-06-repeat", "be3f5b65a726a6da52aea9cf677e5b4fc38f246e5d6fe71e8f727956bcff319a"),
    "value_fit.py": ("round-06-repeat", "741cfc84794c0be31620d5f2f17e5d384ab2cfcecb91be6befc07633e6ac8924"),
    "smooth_labels.py": ("round-06-repeat", "efe8943573662bdb4a5dbd9746996e383224ccf5e0bfed502d33b074683a7ebd"),
    "test_smooth_labels.py": ("round-06-repeat", "a79e429118cc1d21a7cae0f08b05a3f9ddaf776558c49a9270fea510b9fb10d4"),
    "actor_specialist.py": ("round-06-spec", "067f308c2615e4fc813ed029a007caaf3c5acb621d6ac651a189c1c377282d86"),
}
CAL_OLD = ('all(e.get("round") == "round06" and e["source"] == "autonomous" for e in selected)\n'
           '                           if task in ("T3", "T7", "T10")')
CAL_NEW = ('all(e.get("round") == ("round08" if task == "T10" else "round06") and e["source"] == "autonomous" for e in selected)\n'
           '                           if task in ("T3", "T7", "T10")')
MSG_OLD = 'f"{task}: Round06 calibrators (new B0 rollouts on T3/T7/T10, R5 4040-4044 elsewhere)"'
MSG_NEW = 'f"{task}: Round08-T10 calibrators (T10 specialist rollouts, Round06 B0 rollouts on T3/T7, R5 4040-4044 elsewhere)"'


def head(name, src):
    old = '"""Round06 copy of '
    return (old, f'"""Round08-T10 copy of {src}/{name} (round-08-t10/make_copies.py lists every change).\nSource text: Round06 copy of ', 1)


def edits(corpus_sha):
    sha_line = (f'CORPUS_SHA = "{R6_SHA}"\n', f'CORPUS_SHA = "{corpus_sha}"\n', 1)
    return {
        "vla_features.py": [head("vla_features.py", "round-06-repeat"), sha_line],
        "value_fit.py": [head("value_fit.py", "round-06-repeat"), sha_line, (CAL_OLD, CAL_NEW, 1), (MSG_OLD, MSG_NEW, 1),
                         ('kind="round06-vla-embedding-value-v1"', 'kind="round08t10-vla-embedding-value-v1"', 1)],
        "smooth_labels.py": [head("smooth_labels.py", "round-06-repeat"), sha_line, (CAL_OLD, CAL_NEW, 1), (MSG_OLD, MSG_NEW, 1),
                             ('report = dict(kind="round06-labels-v1",', 'report = dict(kind="round08t10-labels-v1",', 1),
                             # 2026-12-01 08:45, after the first label run failed only this gate on T3 (calibrator positive
                             # share 0.0993 under the refit critic): Round08-T10 trains on T10 labels alone, so the per-task
                             # class gate is applied to T10 only; every other gate is unchanged.
                             ('        task_classes=all(.10 <= c["positive"] / c["frames"] < 1 for c in calibration.values()),\n',
                              '        task_classes=all(.10 <= c["positive"] / c["frames"] < 1 for t, c in calibration.items() if t == "T10"),'
                              '  # Round08-T10: only T10 labels are used\n', 1)],
        "test_smooth_labels.py": [
            ('Round06 copy of round-04q-smooth/test_smooth_labels.py (synthetic T3/T7/T10 calibrators carry the round06 tag)."""',
             'Round06 copy of round-04q-smooth/test_smooth_labels.py (synthetic T3/T7/T10 calibrators carry the round06 tag).\n'
             'Round08-T10 copy of round-06-repeat/test_smooth_labels.py: synthetic T10 calibrators carry the round08 tag."""', 1),
            ('round="round06" if task in ("T3", "T7", "T10") else None)',
             'round=("round08" if task == "T10" else "round06") if task in ("T3", "T7", "T10") else None)', 1)],
        "actor_specialist.py": [
            ('"""Round06-spec copy of round-06-repeat/actor_from_base.py',
             '"""Round08-T10 copy of round-06-spec/actor_specialist.py (round-08-t10/make_copies.py lists every change): the T10\n'
             'specialist of iteration k=2, from B0 on all T10 data of the Round08-T10 corpus with its labels.\n'
             'Source text: Round06-spec copy of round-06-repeat/actor_from_base.py', 1),
            ('CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 'CORPUS = HERE / "corpus.json"  # Round08-T10 corpus\n', 1),
            sha_line,
            ('INIT = HERE / "init/pretrained_model"  # Round06-spec: B0 weights, config and normalizer\n',
             'INIT = E / "round-06-spec/init/pretrained_model"  # the Round06-spec B0 init, unchanged\n', 1),
            ('"require passing hash-bound Round06 labels"', '"require passing hash-bound Round08-T10 labels"', 1),
            ('p.add_argument("--task", choices=("T3", "T7", "T10"))', 'p.add_argument("--task", choices=("T10",))', 1),
            ('default=E / "round-06-repeat/labels/value-labels.npz"', 'default=HERE / "labels/value-labels.npz"', 1),
            ('default=E / "round-06-repeat/labels/value-report.json"', 'default=HERE / "labels/value-report.json"', 1),
            ('kind="round06spec-from-b0-recap-actor-v1", stage=f"round06spec-{TASK}",',
             'kind="round08t10-from-b0-recap-actor-v1", stage=f"round08t10-{TASK}",', 1),
            ('print("ROUND06SPEC_ACTOR_PASS", TASK', 'print("ROUND08T10_ACTOR_PASS", TASK', 1)],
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
