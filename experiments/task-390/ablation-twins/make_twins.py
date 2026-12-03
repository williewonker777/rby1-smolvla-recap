"""TASK-390 ablation (Claude, 2026-12-02, user request "그 비교 실험 진행해"): does the RECAP advantage conditioning itself raise
success, or does the same per-task fine-tuning on the same data do it without it?

Twins of the four specialists of the publicly scored Round12 candidate (T3, T9: Round12; T7, T10: Round11). Each twin is
its specialist's training script (sha pinned) with only these replacements:
  - DROPOUT .3 -> 1.0: the advantage text is never appended, so the twin never sees "Advantage: positive/negative";
    every other input, the corpus, labels file (only used for checks), eligible frames, sampling order (torch seed 1000),
    steps (2.12 passes), B0 init, VLM-trainable setting, optimizer, workers and GPU are the specialist's;
  - the deploy export uses mode "unconditional" (stock prompt, no PositiveAdvantageStep) instead of "deploy";
  - the corpus and labels paths point at the specialist's own round folder (the copy lives in ablation-twins/);
  - record kind/stage/marker names.
canonical_deploy_twin.py and smoke_deploy_twin.py are code/canonical_deploy.py and code/smoke_deploy.py with the
advantage-step assertion reversed (no advantage step, no "Advantage" in the tokenized prompt). Usage: make_twins.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SOURCES = {
    "twin_t7.py": ("round-11-iter/actor_t7.py", "5abddbd2ceb089f478ce8e69d04f305044e6130fa3606852d5191909bf7ed198", "round11iter", "ROUND11ITER"),
    "twin_t10.py": ("round-11-iter/actor_t10.py", "2772e53a2bd32b6af5d6b6462f127102d340e33035561a6dcca1b7462a83aaf6", "round11iter", "ROUND11ITER"),
    "twin_t3.py": ("round-12-iter/actor_t3.py", "00db097c9e61d0233868e724696951c459331256af0f9471ff4bebd9457c5b96", "round12iter", "ROUND12ITER"),
    "twin_t9.py": ("round-12-iter/actor_t9.py", "504a1a1efe2a014a2e05ff850b33c78bb1402a7833c5daba15ce1fd8ce770994", "round12iter", "ROUND12ITER"),
    "canonical_deploy_twin.py": ("code/canonical_deploy.py", "bba3b2c00a801f0098c22602f64c3972c6ad6be3b0fb767c7df502d97cef95ea", None, None),
    "smoke_deploy_twin.py": ("code/smoke_deploy.py", "37e35339e7c380a3115c3951ae7b3c90ae1ccb85b1b77dc80b58cd48cda88f49", None, None),
}


def edits(name, tag, marker):
    if name.startswith("twin_"):
        src = SOURCES[name][0]
        return [
            ('"""', f'"""Ablation twin (ablation-twins/make_twins.py): {src} with the advantage text never appended (DROPOUT 1.0)\n'
                    'and an unconditional deploy; everything else unchanged. Source text: ', 1),
            ("STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, .3  # Round06-spec: STEPS per task, set in __main__",
             "STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, 1.0  # ablation twin: the advantage text is never appended", 1),
            ('prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "deploy", copy_files=True)',
             'prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "unconditional", copy_files=True)  # ablation twin', 1),
            (f'kind="{tag}-from-b0-recap-actor-v1", stage=f"{tag}-{{TASK}}",', 'kind="ablation-twin-no-advantage-text-v1", stage=f"twin-{TASK}",', 1),
            (f'print("{marker}_ACTOR_PASS", TASK', 'print("TWIN_ACTOR_PASS", TASK', 1),
            (f'CORPUS = HERE / "corpus.json"  # {"Round11-iter" if tag == "round11iter" else "Round12-iter"} corpus\n',
             f'CORPUS = E / "{Path(src).parent}/corpus.json"  # ablation twin: the specialist\'s corpus\n', 1),
            ('default=HERE / "labels/value-labels.npz"', f'default=E / "{Path(src).parent}/labels/value-labels.npz"', 1),
            ('default=HERE / "labels/value-report.json"', f'default=E / "{Path(src).parent}/labels/value-report.json"', 1),
        ]
    if name == "canonical_deploy_twin.py":
        return [
            ('"""Create an immutable actor package;', '"""Ablation-twin copy of code/canonical_deploy.py: the raw deploy must carry NO advantage step. Source text: Create an immutable actor package;', 1),
            ("assert len(cond)==1 and 'positive' in json.dumps(cond).lower() and 'dropout_probability' not in cond[0].get('config',{}), cond",
             "assert len(cond)==0, cond  # ablation twin: unconditional deploy", 1),
        ]
    return [
        ("def run_one(model_path, observation, positive_expected):",
         "# Ablation-twin copy of code/smoke_deploy.py: raw and ready must NOT carry the advantage text.\n"
         "def run_one(model_path, observation, positive_expected):", 1),
        ("    if positive_expected and 'Advantage: positive' not in text:\n        raise ValueError('Deployment condition missing from tokenized input')",
         "    if 'Advantage' in text:\n        raise ValueError('ablation twin: advantage text present in tokenized input')", 1),
    ]


def render(name):
    src, digest, tag, marker = SOURCES[name]
    text = (E / src).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"{name}: source changed")
    for old, new, count in edits(name, tag, marker):
        if text.count(old) < count or (old != '"""' and text.count(old) != count):
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new, count)
    return text


if __name__ == "__main__":
    check = sys.argv[1:] == ["--check"]
    for name in SOURCES:
        t, out = render(name), HERE / name
        if check:
            if out.read_text() != t:
                raise SystemExit(f"{name} differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{name} already written")
            out.write_text(t)
        print(name, hashlib.sha256(t.encode()).hexdigest())
