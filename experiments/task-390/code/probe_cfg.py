"""CPU diagnostic: where does classifier-free guidance move a RECAP actor's action chunks? Not an evaluation.

TASK-390 2026-11-29 (Claude). Same frames as probe_indicator.py (recorded TRAIN observations from the
actor's corpus, balanced over tasks, grouped by source/outcome/label). For each frame the actor predicts
one 50x16 chunk with the same flow noise at guidance weights beta (0 = unconditional, 1 = positive text,
>1 = CFG via vla_lab/scripts/recap_cfg.py), plus a second noise seed at beta = 1 (sampling spread) and B0.
Distances are mean |difference| / action s.d. (B0 normalizer), arm dims 0-13 and gripper dims 14-15.
Reported per group: distance of each beta to the recorded action, to B0's prediction and to beta = 1.
Open-loop single chunks on recorded states only: says where guidance points, not whether it succeeds.
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

import recap_cfg  # noqa: E402  (vla_lab/scripts)
import recap_processor  # noqa: E402
from probe_indicator import CAMERAS, action_std, pick  # noqa: E402


def processors(policy, path, beta, work):
    """Pre/post processors of `path` with the positive text and, for beta != 1, the CFG step."""
    stock = json.loads((Path(path) / "policy_preprocessor.json").read_text())
    doc = recap_processor.configure_pipeline_json(stock, mode="deploy")
    if beta != 1:
        doc = recap_cfg.configure_cfg_json(doc, beta)
    d = Path(work) / f"beta-{beta:g}"
    d.mkdir(parents=True, exist_ok=False)
    for f in Path(path).iterdir():
        if f.name != "policy_preprocessor.json":
            (d / f.name).symlink_to(f.resolve())
    (d / "policy_preprocessor.json").write_text(json.dumps(doc, indent=2))
    return make_pre_post_processors(policy.config, pretrained_path=str(d),
                                    preprocessor_overrides={"device_processor": {"device": "cpu"}})


def predict(policy, procs, obs, text, seed):
    pre, post = procs
    o = dict(obs)
    o["task"] = [text]
    policy.reset()
    torch.manual_seed(seed)
    with torch.inference_mode():
        return post(policy.predict_action_chunk(pre(o))).detach().cpu().numpy()[0].astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", type=Path, required=True, help="raw or deployed checkpoint (pretrained_model)")
    ap.add_argument("--b0", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--per-group", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--work", type=Path, required=True, help="empty scratch directory for processor copies")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if 1.0 not in a.betas:
        raise ValueError("beta 1 is the reference")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    corpus = json.loads(a.corpus.read_text())["episodes"]
    labels = np.load(a.labels)
    std = action_std(a.b0)
    policy = SmolVLAPolicy.from_pretrained(str(a.policy)).to("cpu").eval()
    procs = {b: processors(policy, a.policy, b, a.work) for b in a.betas}
    b0 = SmolVLAPolicy.from_pretrained(str(a.b0)).to("cpu").eval()
    b0_procs = make_pre_post_processors(b0.config, pretrained_path=str(a.b0),
                                        preprocessor_overrides={"device_processor": {"device": "cpu"}})

    def dist(x, y):
        z = np.abs(x - y) / std
        return dict(arm=float(z[:, :14].mean()), gripper=float(z[:, 14:].mean()))

    datasets, rows = {}, []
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
        rec = row["action"].double().numpy()
        pred = {b: predict(policy, procs[b], obs, e["instruction"], a.seed) for b in a.betas}
        spread = dist(pred[1.0], predict(policy, procs[1.0], obs, e["instruction"], a.seed + 1))
        ref = predict(b0, b0_procs, obs, e["instruction"], a.seed)
        rows.append(dict(group=name, task=e["task"], episode_index=e["episode_index"], frame=t, noise_spread=spread,
                         to_recorded={f"{b:g}": dist(pred[b], rec) for b in a.betas},
                         to_b0={f"{b:g}": dist(pred[b], ref) for b in a.betas},
                         to_beta1={f"{b:g}": dist(pred[b], pred[1.0]) for b in a.betas},
                         b0_to_recorded=dist(ref, rec)))
        print("FRAME", name, e["task"], t, json.dumps({k: round(v["arm"], 4) for k, v in rows[-1]["to_recorded"].items()}), flush=True)
    summary = defaultdict(dict)
    for name in sorted({r["group"] for r in rows}):
        g = [r for r in rows if r["group"] == name]
        mean = lambda key, b=None: {part: float(np.mean([(r[key][b] if b else r[key])[part] for r in g])) for part in ("arm", "gripper")}
        summary[name] = dict(frames=len(g), noise_spread=mean("noise_spread"), b0_to_recorded=mean("b0_to_recorded"),
                             to_recorded={f"{b:g}": mean("to_recorded", f"{b:g}") for b in a.betas},
                             to_b0={f"{b:g}": mean("to_b0", f"{b:g}") for b in a.betas},
                             to_beta1={f"{b:g}": mean("to_beta1", f"{b:g}") for b in a.betas})
    doc = dict(kind="recap-cfg-probe-v1", policy=str(a.policy), b0=str(a.b0), corpus=str(a.corpus), labels=str(a.labels),
               betas=a.betas, per_group=a.per_group, seed=a.seed, seconds=time.monotonic() - started,
               summary=summary, frames=rows,
               limitation="recorded TRAIN observations, open-loop single chunks; not a success evaluation")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print("CFG_PROBE_DONE", a.output, json.dumps({k: {b: round(v["to_recorded"][b]["arm"], 4) for b in v["to_recorded"]} for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
