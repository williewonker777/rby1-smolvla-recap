"""Round06-spec: per-task RECAP specialists (pi*0.6 post-training) for T3, T7, T10, started from B0 (run once).

TASK-390 2026-11-30 (Claude, delegated design, after the Round06 multi-task candidate failed its development
screen 17/40 vs B0 23 and fell below B0 also on the tasks without new data). pi*0.6 does post-training per
target task: "the specialists for each skill l use additional autonomous data. In practice, the specialists are
fine-tuned from the pre-trained model" (Sec. IV-C); Algorithm 1 trains pi_l and V_l on the task's own data D_l;
"After pre-training we start a policy improvement loop for the target task" (Sec. V-D). Here the pre-trained
multi-task model is B0 (smolvla_base + all tasks' demonstrations), and each specialist trains on its own task's
Round06 data only: the 50 oracle demonstrations, every autonomous rollout (earlier rounds and the 60 Round06 B0
repeats) and the verified corrections, with the unchanged Round06 labels (Monte Carlo advantages, chosen by the
pre-registered rule) and recipe; steps = B0's 2.12 passes over the task's eligible frames (the Round04p/06 rule).
The other seven tasks keep B0 itself, so the evaluated candidate is "B0 + three specialists".
Deviations: the critic is Round06's multi-task critic (the paper fine-tunes V_l per task); no separate
demonstration-only fine-tune stage (the demonstrations are forced positive inside the same run, as in every
round here).
This writes actor_specialist.py = round-06-repeat/actor_from_base.py (sha pinned) with only the replacements below.
Usage: make_actor.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-06-repeat/actor_from_base.py"
SRC_SHA = "32cfae30bae802d84ea85cc87a803ca3ef129b32076cd0600369103e6cd96fd8"
OUT = HERE / "actor_specialist.py"
EDITS = [
    ('"""Round06 copy of round-04r-mc/actor_from_base.py',
     '"""Round06-spec copy of round-06-repeat/actor_from_base.py (round-06-spec/make_actor.py lists every change): per-task\n'
     'RECAP specialist started from B0 on its own task\'s Round06 data.\nSource text: Round06 copy of round-04r-mc/actor_from_base.py', 1),
    ('CORPUS = HERE / "corpus.json"\n', 'CORPUS = E / "round-06-repeat/corpus.json"  # Round06 corpus, unchanged\n', 1),
    ('INIT = E / "round-04p-paper/init/pretrained_model"\n', 'INIT = HERE / "init/pretrained_model"  # Round06-spec: B0 weights, config and normalizer\n', 1),
    ('STEPS, WARMUP, LR, DECAY_LR, DROPOUT = 83000, 1000, 1e-4, 2.5e-6, .3  # Round06: B0\'s 2.12 passes over 629024 eligible actor frames\n',
     'STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, .3  # Round06-spec: STEPS per task, set in __main__\n'
     'TASK = None  # Round06-spec: the specialist\'s task, set in __main__\n', 1),
    ('def eligible(e):\n    if e["source"] in ("oracle", "autonomous"):\n',
     'def eligible(e):\n    if TASK is None or e["task"] != TASK:\n        return False  # Round06-spec: only the task\'s own data D_l\n'
     '    if e["source"] in ("oracle", "autonomous"):\n', 1),
    ('    (INIT / "model.safetensors").unlink()\n'
     '    (INIT / "model.safetensors").symlink_to(BASE_WEIGHTS.resolve())\n'
     '    need(sha(INIT / "model.safetensors") == BASE_SHA, "init does not point at smolvla_base")\n',
     '    need(sha(INIT / "model.safetensors") == B0_SHA, "init is not B0")  # Round06-spec: specialists start from B0\n', 1),
    ('    with safe_open(str(BASE_WEIGHTS), "pt") as f:\n', '    with safe_open(str(B0 / "model.safetensors"), "pt") as f:\n', 1),
    ('f"loaded tensor differs from base: {k}"', 'f"loaded tensor differs from B0: {k}"', 1),
    ('doc = dict(kind="round04p-init-from-smolvla-base-v1", model_sha256=BASE_SHA,', 'doc = dict(kind="round06spec-init-from-b0-v1", model_sha256=B0_SHA,', 1),
    ('need(sha(CORPUS) == CORPUS_SHA and sha(INIT / "model.safetensors") == BASE_SHA, "pinned inputs changed")',
     'need(sha(CORPUS) == CORPUS_SHA and sha(INIT / "model.safetensors") == B0_SHA, "pinned inputs changed")', 1),
    ('        for root in {e["dataset_root"] for e in obj["episodes"]}:\n',
     '        for root in {e["dataset_root"] for e in obj["episodes"] if eligible(e)}:  # Round06-spec: own task only\n', 1),
    ('need(model_sha != BASE_SHA, "training did not change weights")', 'need(model_sha != B0_SHA, "training did not change weights")', 1),
    ('kind="round06-from-base-recap-actor-v1", stage="round06",', 'kind="round06spec-from-b0-recap-actor-v1", stage=f"round06spec-{TASK}", task=TASK,', 1),
    ('initial_model_sha256=BASE_SHA,', 'initial_model_sha256=B0_SHA,', 1),
    ('print("ROUND06_ACTOR_PASS"', 'print("ROUND06SPEC_ACTOR_PASS", TASK', 1),
    ('''if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "train"])
    p.add_argument("--labels", type=Path, default=HERE / "labels/value-labels.npz")
    p.add_argument("--value-report", type=Path, default=HERE / "labels/value-report.json")
    p.add_argument("--output", type=Path, default=HERE / "actor-raw")
    p.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    prepare() if a.command == "prepare" else train(a)
''', '''def task_steps():
    """B0's passes over its data (25,000 x 16 / 188,466 = 2.122) over the task's eligible frames, rounded to 1,000."""
    frames = sum(e["preterminal_actions"] - e["actor_start"] for e in load(CORPUS)["episodes"] if eligible(e))
    return int(round(25000 * 16 / 188466 * frames / 16 / 1000) * 1000), frames


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "train"])
    p.add_argument("--task", choices=("T3", "T7", "T10"))
    p.add_argument("--labels", type=Path, default=E / "round-06-repeat/labels/value-labels.npz")
    p.add_argument("--value-report", type=Path, default=E / "round-06-repeat/labels/value-report.json")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.command == "prepare":
        prepare()
    else:
        need(a.task is not None, "--task required")
        TASK = a.task
        STEPS, frames = task_steps()
        a.steps = STEPS
        a.output = a.output or HERE / f"actor-raw-{TASK}"
        print("SPECIALIST", TASK, "frames", frames, "steps", STEPS, flush=True)
        train(a)
''', 1),
]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render():
    text = SRC.read_text()
    if sha(text) != SRC_SHA:
        raise SystemExit("Round06 actor changed")
    for old, new, count in EDITS:
        if text.count(old) != count:
            raise SystemExit(f"expected {count} occurrence(s) of {old[:70]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("actor_specialist.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("actor_specialist.py", sha(t))
