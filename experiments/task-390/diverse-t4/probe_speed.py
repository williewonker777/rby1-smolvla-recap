"""Diverse-T4 mechanism probe (CPU diagnostic, no gate; TASK-390, Claude, 2026-12-03, fixed before the diverse arms trained).

Does the advantage text change how fast the predicted motion is? On recorded T4 frames of B0's speed-1 Round13b rollouts
(scenes 4000-4039, successful episodes, frames t in {0, 60, 120}), each arm predicts its 50x16 chunk with the same flow noise
(two noise seeds). RECAP arms are asked under "<instruction>\\nAdvantage: positive" and "...negative" (the deploy step that
appends the text is removed so the given text is used as is); twins and B0 under the plain instruction.
Speed of a chunk = mean over the 49 steps of the L2 norm of the change of the 14 arm-joint targets (rad per control step).
Reported per arm and condition: mean speed, ratio to B0 on the same frame/noise, and for RECAP arms the positive/negative
speed ratio with a frame bootstrap (2,000 resamples, rng 1000). If the text selects efficient behaviour, recap-div's
positive chunks move faster than its negative chunks, and faster than twin-div's.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

V = Path(__file__).resolve().parent
E = V.parent
sys.path[:0] = [str(V), str(E / "code")]
import arms  # noqa: E402
from probe_indicator import CAMERAS, load_policy, predict  # noqa: E402

PHASES = (0, 60, 120)


def speed(chunk):
    return float(np.linalg.norm(np.diff(chunk[:, :14], axis=0), axis=1).mean())


def frames(n_episodes, seed):
    corpus = json.loads((E / "round-13b-t4/corpus.json").read_text())["episodes"]
    pool = [e for e in corpus if e["task"] == "T4" and e["source"] == "autonomous" and e.get("round") == "round13b"
            and e["success"] and e["preterminal_actions"] > max(PHASES) + 50]
    rng = random.Random(seed)
    chosen = rng.sample(pool, n_episodes)
    return [(e, t) for e in chosen for t in PHASES]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", default=list(arms.ARMS))
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    models = {arm: load_policy(arms.policy(arm)) for arm in a.arms}
    datasets, rows = {}, []
    for e, t in frames(a.episodes, a.seed):
        root = e["dataset_root"]
        if root not in datasets:
            datasets[root] = LeRobotDataset("local/probe", root=root, video_backend="pyav")
        row = datasets[root][e["row_start"] + t]
        if int(row["episode_index"]) != e["physical_episode_index"] or int(row["frame_index"]) != t:
            raise ValueError("physical episode identity mismatch")
        obs = {"observation.state": row["observation.state"][None]}
        obs.update({k: row[k][None] for k in CAMERAS})
        text = e["instruction"]
        rec = dict(episode_index=e["episode_index"], seed=e["seed"], frame=t, speeds={})
        for arm, model in models.items():
            conds = {"positive": text + "\nAdvantage: positive", "negative": text + "\nAdvantage: negative"} \
                if arm.startswith("recap") else {"plain": text}
            for cond, prompt in conds.items():
                rec["speeds"][f"{arm}:{cond}"] = [speed(predict(model, obs, prompt, a.seed + k)) for k in (0, 1)]
        rows.append(rec)
        print("FRAME", e["seed"], t, json.dumps({k: round(float(np.mean(v)), 5) for k, v in rec["speeds"].items()}), flush=True)
    keys = list(rows[0]["speeds"])
    S = {k: np.array([np.mean(r["speeds"][k]) for r in rows]) for k in keys}
    rng = np.random.default_rng(1000)
    idx = rng.integers(0, len(rows), size=(2000, len(rows)))

    def ratio(x, y):
        point = float(S[x].mean() / S[y].mean())
        boot = S[x][idx].mean(1) / S[y][idx].mean(1)
        return dict(point=point, lower95=float(np.percentile(boot, 2.5)), upper95=float(np.percentile(boot, 97.5)))

    summary = dict(mean_speed={k: float(v.mean()) for k, v in S.items()})
    if "B0:plain" in S:
        summary["vs_B0"] = {k: ratio(k, "B0:plain") for k in keys if k != "B0:plain"}
    summary["positive_over_negative"] = {arm: ratio(f"{arm}:positive", f"{arm}:negative") for arm in a.arms if arm.startswith("recap")}
    if "recap-div" in a.arms and "twin-div" in a.arms:
        summary["recap_div_positive_over_twin_div"] = ratio("recap-div:positive", "twin-div:plain")
    doc = dict(kind="diverse-t4-speed-probe-v1", arms=a.arms, episodes=a.episodes, phases=PHASES, seed=a.seed,
               seconds=time.monotonic() - started, summary=summary, frames=rows,
               limitation="recorded speed-1 TRAIN observations, open-loop single chunks; not a success evaluation")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
