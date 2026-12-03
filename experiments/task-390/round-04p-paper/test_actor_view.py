"""CPU checks of actor_from_base.FrameUniformView (no GPU, no training).

Index arithmetic covers every eligible actor frame exactly once with natural source
shares; real items from the merged root and a recovery root have the right identity,
padding, label-consistent text and ~30% dropout. Uses Round04 labels as a stand-in.
"""
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import actor_from_base as A  # noqa: E402


def main():
    from iter_recap_specialist import load_indicators
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    obj = A.load(A.CORPUS)
    labels = load_indicators(A.E / "round-04-training/value/value-labels.npz", obj["episodes"])
    probe = A.FrameUniformView(None, {}, obj["episodes"], labels)
    want = sum(e["preterminal_actions"] - e["actor_start"] for e in obj["episodes"] if A.eligible(e))
    assert len(probe) == want, (len(probe), want)
    seen = Counter()
    for k, e in enumerate(probe.items):
        lo = probe.ends[k - 1] if k else 0
        for idx in (lo, probe.ends[k] - 1):
            got, t = probe.locate(idx)
            assert got is e and e["actor_start"] <= t < e["preterminal_actions"]
        seen[e["source"]] += probe.ends[k] - lo
    total = sum(seen.values())
    print("FRAMES", total, {s: round(v / total, 4) for s, v in seen.items()},
          "unverified_excluded", sum(1 for e in obj["episodes"] if not A.eligible(e)))
    roots = {str(A.REPLAY): None}
    rec = next(e for e in probe.items if e["source"] == "scripted_recovery")
    roots[rec["dataset_root"]] = None
    delta = {"action": [i / 15 for i in range(50)]}
    datasets = {r: LeRobotDataset("local/test", root=r, delta_timestamps=delta, video_backend="pyav") for r in roots}
    view = A.FrameUniformView(datasets[str(A.REPLAY)], datasets, obj["episodes"], labels)
    random.seed(0)
    picks = [i for i in range(len(view)) if view.locate(i)[0]["dataset_root"] in roots]
    sample = random.sample(picks, 60) + [view.ends[probe.items.index(rec)] - 1]
    cond = Counter()
    for idx in sample:
        e, t = view.locate(idx)
        item = view[idx]
        assert item["action"].shape == (50, 16) and item["action_is_pad"].shape == (50,)
        n_valid = min(50, e["preterminal_actions"] - t)
        assert int((~item["action_is_pad"]).sum()) == n_valid
        if n_valid < 50:
            assert (item["action"][n_valid:] == item["action"][n_valid - 1]).all()
        text = item["task"]
        flag = item["iter_flag"]
        if "\nAdvantage: " in text:
            assert text == e["instruction"] + "\nAdvantage: " + ("positive" if flag else "negative")
            cond["cond"] += 1
        else:
            assert text == e["instruction"]
            cond["dropout"] += 1
        if e["source"] == "scripted_recovery":
            assert flag == 1
    print("ITEMS_OK", len(sample), dict(cond))


if __name__ == "__main__":
    main()
