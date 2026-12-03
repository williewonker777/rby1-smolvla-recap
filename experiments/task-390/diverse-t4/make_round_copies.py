"""Diverse-T4 copies of the Round13b-T4 label pipeline and actor, plus the diverse-data twin (run once after build_corpus.py).

TASK-390 2026-12-03 (Claude; user "하나의 작업에 대해서 다양한 모션 동작으로 데이터를 쌓아서 확인해봐").
Usage: make_round_copies.py CORPUS_SHA [--check]. Each copy is its source (sha pinned) with only the replacements below.
  vla_features.py, value_fit.py, smooth_labels.py, test_smooth_labels.py (round-13b-t4 copies): CORPUS_SHA (diverse-t4/
      corpus.json) and record kinds. Critic (VLA-embedding MLP, family folds), Monte Carlo advantages (run with n_step
      100000), calibrators (the Round13b B0 T4 rollouts), 60th-percentile threshold, zero floor, forced positives (oracle,
      verified corrections) and every gate unchanged.
  actor_div_t4.py (round-13b-t4/actor_t4.py): CORPUS_SHA and record names; this folder's corpus and labels. The RECAP arm on
      the diverse data: advantage text with 30% dropout, "Advantage: positive" deploy, 2.12 passes over T4's eligible frames.
  twin_div_t4.py (= rendered actor_div_t4.py): DROPOUT 1.0 and an unconditional deploy (the ablation-twins edits); the twin
      arm on exactly the same frames, sampling order and steps.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
OLD_SHA = "f303cf300557c23af6635043a1b601a151984a0b9e41e23f670dace41cb97461"
PINNED = {
    "vla_features.py": ("round-13b-t4/vla_features.py", "56b3ea7e3ff279b535731421b37b5cd87e75e059f9753b2a10121bd430bcee9e"),
    "value_fit.py": ("round-13b-t4/value_fit.py", "e073760dc9427816342c9c1f2ed2a804ae4d057e431ec34204ffa86aab434075"),
    "smooth_labels.py": ("round-13b-t4/smooth_labels.py", "fc130e178dff5ca1a875a2a4164f2d1bf26109d4915cc67a0982e41a468008de"),
    "test_smooth_labels.py": ("round-13b-t4/test_smooth_labels.py", "520d7c1655c8471b47402de2ded2c7ec970a1b3c0928117bee2aa7f867356fe1"),
    "actor_div_t4.py": ("round-13b-t4/actor_t4.py", "d1a6d9f7dada3d8a5c3657e807affaf93a66986e4ce065e6e23745a8de9b1e3b"),
}
ORDER = ("vla_features.py", "value_fit.py", "smooth_labels.py", "test_smooth_labels.py", "actor_div_t4.py", "twin_div_t4.py")


def head(name):
    return ('"""', f'"""Diverse-T4 copy of round-13b-t4/{PINNED[name][0].split("/")[-1]} (diverse-t4/make_round_copies.py lists every '
                   f'change).\nSource text: ', 1)


def edits(name, corpus_sha):
    sha_line = (f'CORPUS_SHA = "{OLD_SHA}"', f'CORPUS_SHA = "{corpus_sha}"', 1)
    if name == "vla_features.py":
        return [head(name), sha_line]
    if name == "value_fit.py":
        return [head(name), sha_line, ('kind="round13bt4-vla-embedding-value-v1"', 'kind="diverset4-vla-embedding-value-v1"', 1)]
    if name == "smooth_labels.py":
        return [head(name), sha_line, ('kind="round13bt4-labels-v1"', 'kind="diverset4-labels-v1"', 1)]
    if name == "test_smooth_labels.py":
        return [head(name)]
    if name == "actor_div_t4.py":
        return [head(name), sha_line,
                ('CORPUS = HERE / "corpus.json"  # Round13b-T4 corpus', 'CORPUS = HERE / "corpus.json"  # diverse-T4 corpus', 1),
                ('kind="round13bt4-from-b0-recap-actor-v1", stage=f"round13bt4-{TASK}",',
                 'kind="diverset4-from-b0-recap-actor-v1", stage=f"diverset4-{TASK}",', 1),
                ('print("ROUND13BT4_ACTOR_PASS", TASK', 'print("DIVERSET4_ACTOR_PASS", TASK', 1)]
    if name == "twin_div_t4.py":
        return [('"""', '"""Diverse-T4 twin (diverse-t4/make_round_copies.py): actor_div_t4.py with the advantage text never appended '
                        '(DROPOUT 1.0)\nand an unconditional deploy; everything else unchanged. Source text: ', 1),
                ("STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, .3  # Round06-spec: STEPS per task, set in __main__",
                 "STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, 1.0  # twin: the advantage text is never appended", 1),
                ('prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "deploy", copy_files=True)',
                 'prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "unconditional", copy_files=True)  # twin', 1),
                ('kind="diverset4-from-b0-recap-actor-v1", stage=f"diverset4-{TASK}",',
                 'kind="diverset4-twin-no-advantage-text-v1", stage=f"diverset4-twin-{TASK}",', 1),
                ('print("DIVERSET4_ACTOR_PASS", TASK', 'print("DIVERSET4_TWIN_ACTOR_PASS", TASK', 1)]
    raise KeyError(name)


def render(name, corpus_sha):
    if name == "twin_div_t4.py":
        text = render("actor_div_t4.py", corpus_sha)
    else:
        src, digest = PINNED[name]
        text = (E / src).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != digest:
            raise SystemExit(f"{name}: source changed")
    for old, new, count in edits(name, corpus_sha):
        if text.count(old) < count or (old != '"""' and text.count(old) != count):
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new, count)
    return text


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or len(args[0]) != 64:
        raise SystemExit("usage: make_round_copies.py CORPUS_SHA [--check]")
    corpus_sha, check = args[0], args[1:] == ["--check"]
    actual = hashlib.sha256((HERE / "corpus.json").read_bytes()).hexdigest()
    if actual != corpus_sha:
        raise SystemExit(f"corpus.json sha {actual} != {corpus_sha}")
    for name in ORDER:
        t, out = render(name, corpus_sha), HERE / name
        if check:
            if out.read_text() != t:
                raise SystemExit(f"{name} differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{name} already written")
            out.write_text(t)
        print(name, hashlib.sha256(t.encode()).hexdigest())
