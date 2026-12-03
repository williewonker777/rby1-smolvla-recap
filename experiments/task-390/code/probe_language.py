"""CPU diagnostic: how strongly does a SmolVLA policy use its language input at all?

TASK-390 2026-11-29 (Claude), after the Round04r 20,000-step probe: with labels that carry about seven
times more action information than Round04q's, the actor's positive-vs-negative action difference
stayed at 0.009-0.011 action s.d. (ratio to the sampling spread 0.245 vs 0.255). Question: is the
language pathway of these expert-only fine-tuned policies weak in general (task identity read from the
images), so that a one-word change cannot steer them?
Same frames as probe_indicator.py (recorded TRAIN observations, balanced over tasks). For each frame
and policy, one 50x16 chunk with the same flow noise for
  own      : the frame's own instruction (RECAP actors: + "\\nAdvantage: positive", the deployed text)
  swap1/2  : the instruction of task T(i+1) / T(i+5) (same suffix rule)
  generic  : "Complete the task." instead of the instruction (same suffix rule; the RECAP step refuses empty text)
  spread   : own instruction, second noise seed
Distances: mean |difference| / B0 action s.d., arm dims 0-13 and gripper 14-15. Not an evaluation.
Usage: probe_language.py --policy NAME=DIR[:recap] ... --b0 DIR --corpus C --labels NPZ --output JSON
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

import recap_processor  # noqa: E402
from probe_indicator import CAMERAS, action_std, pick  # noqa: E402


def processors(policy, path, recap, work):
    if not recap:
        return make_pre_post_processors(policy.config, pretrained_path=str(path),
                                        preprocessor_overrides={"device_processor": {"device": "cpu"}})
    stock = json.loads((Path(path) / "policy_preprocessor.json").read_text())
    doc = recap_processor.configure_pipeline_json(stock, mode="deploy")
    d = Path(work)
    d.mkdir(parents=True, exist_ok=False)
    for f in Path(path).iterdir():
        if f.name != "policy_preprocessor.json":
            (d / f.name).symlink_to(f.resolve())
    (d / "policy_preprocessor.json").write_text(json.dumps(doc, indent=2))
    return make_pre_post_processors(policy.config, pretrained_path=str(d),
                                    preprocessor_overrides={"device_processor": {"device": "cpu"}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", action="append", required=True, help="NAME=DIR or NAME=DIR:recap")
    ap.add_argument("--b0", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--work", type=Path, required=True)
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
    instr = {}
    for e in corpus:
        instr.setdefault(e["task"], e["instruction"])
    tasks = sorted(instr, key=lambda t: int(t[1:]))

    def other(task, k):
        return instr[tasks[(tasks.index(task) + k) % len(tasks)]]

    frames = []
    datasets = {}
    for name, e, t in pick(corpus, labels, a.per_group, a.seed):
        root = e["dataset_root"]
        if root not in datasets:
            datasets[root] = LeRobotDataset("local/probe", root=root, video_backend="pyav")
        row = datasets[root][e["row_start"] + t]
        if int(row["episode_index"]) != e["physical_episode_index"] or int(row["frame_index"]) != t:
            raise ValueError("physical episode identity mismatch")
        obs = {"observation.state": row["observation.state"][None]}
        obs.update({k: row[k][None] for k in CAMERAS})
        frames.append((name, e, t, obs))

    def dist(x, y):
        z = np.abs(x - y) / std
        return dict(arm=float(z[:, :14].mean()), gripper=float(z[:, 14:].mean()))

    result = {}
    for spec in a.policy:
        pname, rest = spec.split("=", 1)
        recap = rest.endswith(":recap")
        path = Path(rest[:-len(":recap")] if recap else rest)
        policy = SmolVLAPolicy.from_pretrained(str(path)).to("cpu").eval()
        pre, post = processors(policy, path, recap, a.work / pname)

        def chunk(obs, text, seed):
            o = dict(obs)
            o["task"] = [text]
            policy.reset()
            torch.manual_seed(seed)
            with torch.inference_mode():
                return post(policy.predict_action_chunk(pre(o))).detach().cpu().numpy()[0].astype(np.float64)

        rows = []
        for name, e, t, obs in frames:
            own = chunk(obs, e["instruction"], a.seed)
            rows.append(dict(group=name, task=e["task"], frame=t,
                             swap1=dist(chunk(obs, other(e["task"], 1), a.seed), own),
                             swap5=dist(chunk(obs, other(e["task"], 5), a.seed), own),
                             generic=dist(chunk(obs, "Complete the task.", a.seed), own),
                             spread=dist(chunk(obs, e["instruction"], a.seed + 1), own)))
            print("FRAME", pname, name, e["task"], t, {k: round(rows[-1][k]["arm"], 4) for k in ("swap1", "swap5", "generic", "spread")}, flush=True)
        summary = {}
        for key in ("swap1", "swap5", "generic", "spread"):
            summary[key] = {part: float(np.mean([r[key][part] for r in rows])) for part in ("arm", "gripper")}
        summary["swap_over_spread_arm"] = (summary["swap1"]["arm"] + summary["swap5"]["arm"]) / 2 / summary["spread"]["arm"]
        result[pname] = dict(path=str(path), recap_text=recap, summary=summary, frames=rows)
        del policy, pre, post
    doc = dict(kind="language-probe-v1", corpus=str(a.corpus), labels=str(a.labels), per_group=a.per_group, seed=a.seed,
               seconds=time.monotonic() - started, policies=result,
               limitation="recorded TRAIN observations, open-loop single chunks; not a success evaluation")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print("LANGUAGE_PROBE_DONE", json.dumps({k: v["summary"] for k, v in result.items()}), flush=True)


if __name__ == "__main__":
    main()
