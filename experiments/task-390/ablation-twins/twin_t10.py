"""Ablation twin (ablation-twins/make_twins.py): round-11-iter/actor_t10.py with the advantage text never appended (DROPOUT 1.0)
and an unconditional deploy; everything else unchanged. Source text: Round11-iter copy of round-09-vlm/actor_t10.py (round-11-iter/make_copies.py): Round11 corpus and labels.
Source text: Round09-vlm copy of round-08-t10/actor_specialist.py (round-09-vlm/make_files.py): VLM language layers trainable.
Source text: Round08-T10 copy of round-06-spec/actor_specialist.py (round-08-t10/make_copies.py lists every change): the T10
specialist of iteration k=2, from B0 on all T10 data of the Round08-T10 corpus with its labels.
Source text: Round06-spec copy of round-06-repeat/actor_from_base.py (round-06-spec/make_actor.py lists every change): per-task
RECAP specialist started from B0 on its own task's Round06 data.
Source text: Round06 copy of round-04r-mc/actor_from_base.py (round-06-repeat/make_copies.py lists every change).
Source text: Round04r actor (copy of round-04q-smooth/actor_from_base.py; only the labels and record names change).

Labels: round-04r-mc/labels (Monte Carlo advantages, N spans every episode; otherwise Round04q).
Round04q text: Round04q actor (copy of round-04p-paper/actor_from_base.py; only the labels and record names change).

Labels: round-04q-smooth/labels from smooth_labels.py (Round04p critic values averaged over 25 frames,
exact zero advantages, zero floor). Same init (round-04p-paper/init: smolvla_base weights with B0
config/normalizer), corpus C978 and 60,000-step recipe.
Round04p text: RECAP from the pre-trained checkpoint on all data (paper items 5 and 7).

pi*0.6 Sec. V-D / Algorithm 1: each iteration fine-tunes the policy from the pre-trained
checkpoint on all data collected so far, with I_t from the current value function.
Here the policy starts from smolvla_base weights (the checkpoint B0 itself started from)
with B0's config, rename map and normalizer (oracle statistics), and B0's recipe at B0's
number of passes over the data: B0 drew 25,000 x 16 samples from 188,466 oracle frames
(2.12 passes); C978 has 448,617 eligible actor frames, so 60,000 steps (2.14 passes).
Batch 16, AdamW lr 1e-4 (betas .9/.95, wd 1e-10, clip 10), cosine warmup 1,000 / decay
60,000 to 2.5e-6, seed 1000, 4 workers, checkpoints every 20,000 updates (crash insurance; the
final one is deployed). (2026-11-29: raised from 25,000 before the run
started; at 25,000 every frame would be seen 0.89 times, less than half of B0's exposure.)

Item 7: every eligible actor frame of C978 is equally likely (stock shuffled loader over
a map-style view), so oracle, autonomous and verified-teacher frames appear in their
natural proportions. Unverified teacher episodes stay critic-only; a recovery's replayed
prefix belongs to its parent autonomous episode (actor_start), as before.
Text: "\\nAdvantage: positive|negative" from value_fit labels, dropped 30% of the time;
the deployed preprocessor appends "\\nAdvantage: positive" (beta = 1).

Commands:  prepare -> init/pretrained_model (symlinks) + CPU load check
           train   -> raw/ (lerobot checkpoint, deploy/, actor_run.json)
"""
import argparse
import copy
import json
import random
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
sys.path[:0] = [str(P / "vla_lab/scripts"), str(P / "scripts")]

BASE_WEIGHTS = W / "hf-cache/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6/model.safetensors"
BASE_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
B0 = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
B0_SHA = "8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3"
CORPUS = E / "round-11-iter/corpus.json"  # ablation twin: the specialist's corpus
CORPUS_SHA = "6f67b2818f8a042c87d5f01118f9fd840d856e915aa80cd6919b7dd44e2c491b"
REPLAY = W / "datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
INIT = E / "round-06-spec/init/pretrained_model"  # the Round06-spec B0 init, unchanged
STEPS, WARMUP, LR, DECAY_LR, DROPOUT = None, 1000, 1e-4, 2.5e-6, 1.0  # ablation twin: the advantage text is never appended
TASK = None  # Round06-spec: the specialist's task, set in __main__


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def eligible(e):
    if TASK is None or e["task"] != TASK:
        return False  # Round06-spec: only the task's own data D_l
    if e["source"] in ("oracle", "autonomous"):
        return True
    return e["source"] == "scripted_recovery" and e.get("correction_verified") is True and e.get("success") is True


class FrameUniformView:
    """Map-style: index -> (episode, actor frame) over all eligible actor frames."""

    def __init__(self, reference, datasets, episodes, labels, dropout=DROPOUT):
        self.reference, self.datasets, self.labels, self.dropout = reference, datasets, labels, dropout
        self.items = [e for e in episodes if eligible(e)]
        need(self.items and all(0 <= e["actor_start"] < e["preterminal_actions"] for e in self.items), "bad actor bounds")
        self.ends = [int(x) for x in np.cumsum([e["preterminal_actions"] - e["actor_start"] for e in self.items])]

    def __getattr__(self, key):
        if key.startswith("__"):
            raise AttributeError(key)
        return getattr(self.reference, key)

    def __len__(self):
        return self.ends[-1]

    @property
    def num_frames(self):
        return len(self)

    @property
    def num_episodes(self):
        return len(self.items)

    @property
    def episodes(self):
        return None

    def locate(self, index):
        k = bisect_right(self.ends, index)
        e = self.items[k]
        return e, e["actor_start"] + index - (self.ends[k - 1] if k else 0)

    def __getitem__(self, index):
        import torch
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError(index)
        e, t = self.locate(index)
        item = dict(self.datasets[e["dataset_root"]][e["row_start"] + t])
        if (int(item["episode_index"]) != e["physical_episode_index"] or int(item["frame_index"]) != t
                or item["task"] != e["instruction"]):
            raise ValueError("physical episode identity mismatch")
        pad = torch.arange(50) + t >= e["preterminal_actions"]
        action = item["action"].clone()
        if action.shape != (50, 16) or not torch.isfinite(action).all() or pad[0]:
            raise ValueError("invalid action chunk")
        action[pad] = action[int((~pad).sum()) - 1].clone()
        item["action"], item["action_is_pad"] = action, pad
        flag = int(self.labels[f"labels_{e['episode_index']}"][t])
        if e["source"] == "scripted_recovery" and flag != 1:
            raise ValueError("verified correction not positive")
        item["iter_source"] = e["source"]
        item["iter_flag"] = flag
        if random.random() >= self.dropout:
            item["task"] += "\nAdvantage: " + ("positive" if flag else "negative")
        return item


def prepare():
    import torch
    from safetensors import safe_open
    from train_recap_actor import prepare_checkpoint, sha
    need(sha(BASE_WEIGHTS) == BASE_SHA and sha(B0 / "model.safetensors") == B0_SHA, "pinned weights changed")
    need(not INIT.exists(), "init already exists")
    INIT.parent.mkdir(parents=True, exist_ok=True)
    prepare_checkpoint(B0, INIT, "unconditional")  # B0 config, rename, normalizer; padding bridge
    need(sha(INIT / "model.safetensors") == B0_SHA, "init is not B0")  # Round06-spec: specialists start from B0
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(str(INIT)).to("cpu")
    state = policy.state_dict()
    checked = 0
    with safe_open(str(B0 / "model.safetensors"), "pt") as f:
        need(set(f.keys()) == set(state), "policy/base key mismatch")
        for k in f.keys():
            need(torch.equal(state[k].float(), f.get_tensor(k).float()), f"loaded tensor differs from B0: {k}")
            checked += 1
    doc = dict(kind="round06spec-init-from-b0-v1", model_sha256=B0_SHA, config_from=str(B0),
               b0_model_sha256=B0_SHA, tensors_equal_to_base=checked,
               preprocessor_steps=[s.get("registry_name") or s.get("class") for s in load(INIT / "policy_preprocessor.json")["steps"]])
    (INIT.parent / "init-check.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("INIT_READY", INIT, checked, flush=True)


def train(a):
    import torch
    from lerobot.scripts import lerobot_train
    from train_recap_actor import prepare_checkpoint, sha, RENAME
    from iter_recap_specialist import load_indicators
    from collect_recap_rollouts import policy_identity
    need(not a.output.exists(), "fresh output required")
    need(sha(CORPUS) == CORPUS_SHA and sha(INIT / "model.safetensors") == B0_SHA, "pinned inputs changed")
    obj = load(CORPUS)
    report = load(a.value_report)
    need(report.get("viable") is True and report["manifest_sha256"] == CORPUS_SHA
         and report["labels_sha256"] == sha(a.labels), "require passing hash-bound Round08-T10 labels")
    labels = load_indicators(a.labels, obj["episodes"])
    from transformers import AutoTokenizer
    token_config = next(step["config"] for step in load(INIT / "policy_preprocessor.json")["steps"]
                        if step.get("registry_name") == "tokenizer_processor")
    tokenizer = AutoTokenizer.from_pretrained(token_config["tokenizer_name"], local_files_only=True)
    for instruction in {e["instruction"] for e in obj["episodes"]}:
        for indicator in ("positive", "negative"):
            text = instruction + "\nAdvantage: " + indicator + "\n"
            need(len(tokenizer(text, truncation=False)["input_ids"]) <= token_config["max_length"],
                 "advantage condition would be truncated")
    view_probe = FrameUniformView(None, {}, obj["episodes"], labels)
    expected = Counter()
    for e in view_probe.items:
        expected[e["source"]] += e["preterminal_actions"] - e["actor_start"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    stock, argv = lerobot_train.make_dataset, sys.argv[:]
    factory, update = lerobot_train.make_pre_post_processors, lerobot_train.update_policy
    consumed, pending = Counter(), Counter()

    class CountedProcessor:
        def __init__(self, processor):
            self.processor = processor

        def __getattr__(self, key):
            return getattr(self.processor, key)

        def __call__(self, batch):
            sources = batch.pop("iter_source")
            flags = batch.pop("iter_flag").tolist()
            pending.clear()
            for source, flag, text in zip(sources, flags, batch["task"], strict=True):
                pending[source] += 1
                pending["label_positive" if flag else "label_negative"] += 1
                cond = text.split("Advantage: ")[-1] if "\nAdvantage: " in text else "dropout"
                need(cond in ("dropout", "positive", "negative") and (cond == "dropout" or (cond == "positive") == bool(flag)),
                     "condition text does not match label")
                pending[cond] += 1
            return self.processor(batch)

    def counted_factory(*args, **kwargs):
        # Keep the init's saved B0 normalizer (oracle statistics), as in every earlier round.
        kwargs.pop("dataset_stats", None)
        for key, step in (("preprocessor_overrides", "normalizer_processor"),
                          ("postprocessor_overrides", "unnormalizer_processor")):
            if key in kwargs:
                kwargs[key] = dict(kwargs[key])
                kwargs[key].pop(step, None)
        pre, post = factory(*args, **kwargs)
        return CountedProcessor(pre), post

    def counted_update(*args, **kwargs):
        result = update(*args, **kwargs)
        consumed.update(pending)
        consumed["updates"] += 1
        return result

    lerobot_train.make_pre_post_processors = counted_factory
    lerobot_train.update_policy = counted_update
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 12 * 1024 ** 3 / total))

    def make(cfg):
        reference = stock(cfg)
        datasets = {str(REPLAY): reference}
        for root in {e["dataset_root"] for e in obj["episodes"] if eligible(e)}:  # Round06-spec: own task only
            if root not in datasets:
                child = copy.deepcopy(cfg)
                child.dataset.root = root
                child.dataset.repo_id = "local/iter-recap"
                datasets[root] = stock(child)
        return FrameUniformView(reference, datasets, obj["episodes"], labels)

    lerobot_train.make_dataset = make
    sys.argv = ["lerobot-train", f"--policy.path={INIT}", "--policy.device=cuda", "--policy.push_to_hub=false",
                f"--policy.optimizer_lr={LR}", f"--policy.scheduler_warmup_steps={WARMUP}",
                f"--policy.scheduler_decay_steps={STEPS}", f"--policy.scheduler_decay_lr={DECAY_LR}",
                "--dataset.repo_id=local/RBY1-T1-T10-RECAP-MIXED", f"--dataset.root={REPLAY}",
                f"--rename_map={json.dumps(RENAME)}", "--batch_size=16", "--num_workers=4",
                "--seed=1000", "--wandb.enable=false", "--log_freq=100", "--policy.train_expert_only=false",  # Round09-vlm
                f"--steps={a.steps}", f"--save_freq={min(a.steps, 20000)}", f"--output_dir={a.output}"]
    try:
        lerobot_train.main()
    finally:
        lerobot_train.make_dataset, sys.argv = stock, argv
        lerobot_train.make_pre_post_processors = factory
        lerobot_train.update_policy = update
    need(consumed["updates"] == a.steps, "optimizer update count mismatch")
    drawn = sum(consumed[s] for s in expected)
    shares = {s: dict(expected=expected[s] / sum(expected.values()), consumed=consumed[s] / drawn) for s in expected}
    tolerance = max(.01, 4 * (.25 / drawn) ** .5)  # 4 binomial s.d. at worst; .01 at full budget
    need(all(abs(v["expected"] - v["consumed"]) < tolerance for v in shares.values()), f"non-uniform frame sampling {shares}")
    last = (a.output / "checkpoints/last").resolve(strict=True)
    need(int(last.name) == a.steps, "final update missing")
    deploy = a.output / "deploy"
    deploy.mkdir()
    prepare_checkpoint(last / "pretrained_model", deploy / "pretrained_model", "unconditional", copy_files=True)  # ablation twin
    model_sha = sha(deploy / "pretrained_model/model.safetensors")
    need(model_sha != B0_SHA, "training did not change weights")
    record = dict(kind="ablation-twin-no-advantage-text-v1", stage=f"twin-{TASK}", train_expert_only=False, task=TASK, optimizer_consumed_counts=dict(consumed),
                  steps=a.steps, batch_size=16, seed=1000, lr=LR, warmup=WARMUP, decay_lr=DECAY_LR, dropout=DROPOUT,
                  sampling="uniform over eligible actor frames (stock shuffle)", source_frame_shares=shares,
                  initial_model_sha256=B0_SHA, model_sha256=model_sha, base_identity=policy_identity(INIT),
                  config_normalizer_from_b0_sha256=B0_SHA, manifest_sha256=CORPUS_SHA, labels_sha256=sha(a.labels),
                  value_report_sha256=sha(a.value_report),
                  torch_reserved_peak_mib=torch.cuda.max_memory_reserved() // 1024 ** 2)
    (a.output / "actor_run.json").write_text(json.dumps(record, indent=2) + "\n")
    print("TWIN_ACTOR_PASS", TASK, deploy, json.dumps(shares), flush=True)


def task_steps():
    """B0's passes over its data (25,000 x 16 / 188,466 = 2.122) over the task's eligible frames, rounded to 1,000."""
    frames = sum(e["preterminal_actions"] - e["actor_start"] for e in load(CORPUS)["episodes"] if eligible(e))
    return int(round(25000 * 16 / 188466 * frames / 16 / 1000) * 1000), frames


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "train"])
    p.add_argument("--task", choices=("T10",))
    p.add_argument("--labels", type=Path, default=E / "round-11-iter/labels/value-labels.npz")
    p.add_argument("--value-report", type=Path, default=E / "round-11-iter/labels/value-report.json")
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
