"""Diverse-motion T4 test: generated copies (TASK-390, Claude, 2026-12-03; user "이 논문이 효과가 있다는게 궁금한데 하나의 작업에
대해서 다양한 모션 동작으로 데이터를 쌓아서 확인해봐").

Each copy is its source (sha pinned) with only the replacements listed in edits(); usage: make_copies.py [--check] [NAME ...]
  twin_mono_t4.py  round-13b-t4/actor_t4.py with the advantage text never appended (DROPOUT 1.0) and an unconditional deploy,
                   on the Round13b-T4 corpus and labels (the "monotonous" data of the Round13b T4 specialist). Same edits as
                   ablation-twins/make_twins.py; everything else (frames, sampling order, steps, B0 init, VLM-trainable) is the
                   Round13b T4 specialist's.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SOURCES = {
    "twin_mono_t4.py": ("round-13b-t4/actor_t4.py", "d1a6d9f7dada3d8a5c3657e807affaf93a66986e4ce065e6e23745a8de9b1e3b"),
}


def edits(name):
    if name == "twin_mono_t4.py":
        return [
            ('"""', '"""Diverse-T4 test, twin of the monotonous-data specialist (diverse-t4/make_copies.py): round-13b-t4/actor_t4.py '
                    'with the advantage\ntext never appended (DROPOUT 1.0) and an unconditional deploy; everything else unchanged. '
                    'Source text: ', 1),
            ("STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, .3  # Round06-spec: STEPS per task, set in __main__",
             "STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, 1.0  # twin: the advantage text is never appended", 1),
            ('prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "deploy", copy_files=True)',
             'prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "unconditional", copy_files=True)  # twin', 1),
            ('kind="round13bt4-from-b0-recap-actor-v1", stage=f"round13bt4-{TASK}",',
             'kind="diverse-t4-twin-mono-no-advantage-text-v1", stage=f"twin-mono-{TASK}",', 1),
            ('print("ROUND13BT4_ACTOR_PASS", TASK', 'print("TWIN_MONO_ACTOR_PASS", TASK', 1),
            ('CORPUS = HERE / "corpus.json"  # Round13b-T4 corpus\n',
             'CORPUS = E / "round-13b-t4/corpus.json"  # twin: the Round13b-T4 specialist\'s corpus\n', 1),
            ('default=HERE / "labels/value-labels.npz"', 'default=E / "round-13b-t4/labels/value-labels.npz"', 1),
            ('default=HERE / "labels/value-report.json"', 'default=E / "round-13b-t4/labels/value-report.json"', 1),
        ]
    raise KeyError(name)


def render(name):
    src, digest = SOURCES[name]
    text = (E / src).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"{name}: source changed")
    for old, new, count in edits(name):
        if text.count(old) < count or (old != '"""' and text.count(old) != count):
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new, count)
    return text


if __name__ == "__main__":
    args = sys.argv[1:]
    check = "--check" in args
    names = [a for a in args if a != "--check"] or list(SOURCES)
    for name in names:
        t, out = render(name), HERE / name
        if check:
            if out.read_text() != t:
                raise SystemExit(f"{name} differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{name} already written")
            out.write_text(t)
        print(name, hashlib.sha256(t.encode()).hexdigest())
