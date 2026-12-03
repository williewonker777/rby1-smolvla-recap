"""Does a RECAP actor use its advantage text? CPU diagnostic on recorded TRAIN frames, not an evaluation.

Frames come from the actor's own corpus and labels, in four groups: autonomous failed episodes
labeled negative, autonomous successful episodes labeled positive, oracle frames labeled positive
and oracle frames labeled negative. Each group is balanced over tasks, and every frame has a full
50-step recorded chunk. For each frame the 50x16 chunk is predicted with the same flow noise under
"<instruction>\\nAdvantage: positive", "...negative" and the plain instruction. A second noise seed
under "positive" measures the sampling spread. B0 gives the reference prediction.
Distances are mean |difference| / action std (B0 normalizer), split into arm joints (0-13) and
grippers (14-15). If the indicator is in use, d(pos, neg) is well above zero relative to the
sampling spread, and the recorded chunk is closer to the matching condition.
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

CAMERAS = ("observation.images.front", "observation.images.left", "observation.images.right")


def load_policy(path):
    policy = SmolVLAPolicy.from_pretrained(str(path)).to("cpu").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}})
    pre.steps = [s for s in pre.steps if type(s).__name__ != "PositiveAdvantageStep"]
    return policy, pre, post


def predict(model, obs, text, seed):
    policy, pre, post = model
    o = dict(obs)
    o["task"] = [text]
    policy.reset()
    torch.manual_seed(seed)
    with torch.inference_mode():
        return post(policy.predict_action_chunk(pre(o))).detach().cpu().numpy()[0].astype(np.float64)


def action_std(b0):
    files = sorted(Path(b0).glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    with safe_open(str(files[0]), "pt") as f:
        key = next(k for k in f.keys() if k.endswith("action.std"))
        return f.get_tensor(key).double().numpy()


def pick(corpus, labels, per_group, seed):
    rng = random.Random(seed)
    groups = {"autonomous_failure_negative": ("autonomous", False, 0),
              "autonomous_success_positive": ("autonomous", True, 1),
              "oracle_positive": ("oracle", True, 1), "oracle_negative": ("oracle", True, 0)}
    chosen = []
    tasks = sorted({e["task"] for e in corpus}, key=lambda s: int(s[1:]))
    for name, (source, success, flag) in groups.items():
        for k in range(per_group):
            task = tasks[k % len(tasks)]
            pool = []
            for e in corpus:
                if e["source"] != source or e["success"] != success or e["task"] != task:
                    continue
                f = labels[f"labels_{e['episode_index']}"]
                pool += [(e, t) for t in range(e["actor_start"], e["preterminal_actions"] - 50) if int(f[t]) == flag]
            if pool:
                e, t = rng.choice(pool)
                chosen.append((name, e, t))
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--b0", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    corpus = json.loads(a.corpus.read_text())["episodes"]
    labels = np.load(a.labels)
    std = action_std(a.b0)
    cand, b0 = load_policy(a.policy), load_policy(a.b0)
    datasets = {}
    rows = []

    def dist(x, y):
        z = np.abs(x - y) / std
        return dict(arm=float(z[:, :14].mean()), gripper=float(z[:, 14:].mean()))

    for name, e, t in pick(corpus, labels, a.per_group, a.seed):
        root = e["dataset_root"]
        if root not in datasets:
            datasets[root] = LeRobotDataset("local/probe", root=root, video_backend="pyav",
                                            delta_timestamps={"action": [i / 15 for i in range(50)]})
        row = datasets[root][e["row_start"] + t]
        if int(row["episode_index"]) != e["physical_episode_index"] or int(row["frame_index"]) != t:
            raise ValueError("physical episode identity mismatch")
        obs = {"observation.state": row["observation.state"][None]}
        obs.update({k: row[k][None] for k in CAMERAS})
        text = e["instruction"]
        rec = row["action"].double().numpy()
        pos = predict(cand, obs, text + "\nAdvantage: positive", a.seed)
        neg = predict(cand, obs, text + "\nAdvantage: negative", a.seed)
        plain = predict(cand, obs, text, a.seed)
        pos2 = predict(cand, obs, text + "\nAdvantage: positive", a.seed + 1)
        ref = predict(b0, obs, text, a.seed)
        rows.append(dict(group=name, task=e["task"], episode_index=e["episode_index"], frame=t,
                         pos_neg=dist(pos, neg), pos_plain=dist(pos, plain), noise_spread=dist(pos, pos2),
                         pos_rec=dist(pos, rec), neg_rec=dist(neg, rec), plain_rec=dist(plain, rec),
                         b0_rec=dist(ref, rec), pos_b0=dist(pos, ref)))
        print("FRAME", name, e["task"], t, json.dumps(rows[-1]["pos_neg"]), json.dumps(rows[-1]["noise_spread"]), flush=True)
    summary = defaultdict(dict)
    for name in sorted({r["group"] for r in rows}):
        g = [r for r in rows if r["group"] == name]
        for key in ("pos_neg", "pos_plain", "noise_spread", "pos_rec", "neg_rec", "plain_rec", "b0_rec", "pos_b0"):
            summary[name][key] = {part: float(np.mean([r[key][part] for r in g])) for part in ("arm", "gripper")}
        match = "neg_rec" if name.endswith("negative") else "pos_rec"
        other = "pos_rec" if match == "neg_rec" else "neg_rec"
        summary[name]["matching_condition_closer_share_arm"] = float(np.mean([r[match]["arm"] < r[other]["arm"] for r in g]))
        summary[name]["frames"] = len(g)
    doc = dict(kind="recap-indicator-probe-v1", policy=str(a.policy), b0=str(a.b0), corpus=str(a.corpus),
               labels=str(a.labels), per_group=a.per_group, seed=a.seed, seconds=time.monotonic() - started,
               summary=summary, frames=rows,
               limitation="recorded TRAIN observations, open-loop single chunks; not a success evaluation")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(doc, f, indent=2)
    print("PROBE_DONE", a.output, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
