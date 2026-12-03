"""CPU checks for vla_features.py (no GPU, no simulator, writes only to a temp dir).

1. Routing: with a stub embedder (exact per-frame pixel statistics), every routed frame of
   3 oracle episodes in the merged root and 2 rollout roots equals the same frame read by
   LeRobotDataset (pyav) at that index, and terminal rows equal the terminal NPZ.
2. Embedding: Embedder on 2 real frames equals SmolVLA's own prepare_images +
   vlm_with_expert.embed_image path (mean over tokens) on the same LeRobotDataset item.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vla_features as V  # noqa: E402


def stub(frames):
    """8x8 per-channel mean grid in pixel units (192 values), zero padded to 960."""
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).double()
    grid = torch.nn.functional.adaptive_avg_pool2d(x, (8, 8)).flatten(1).numpy()
    return np.concatenate([grid, np.zeros((len(x), V.DIM - 192))], 1).astype(np.float16)


def grid_of(item, cam):
    rgb = (item["observation.images." + cam].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return stub([rgb])[0][:192].astype(float)


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    corpus = json.loads(V.CORPUS.read_text())
    es = corpus["episodes"]
    base = Path(es[0]["dataset_root"])
    oracle = [e for e in es if e["dataset_root"] == str(base) and e["source"] == "oracle"][:2]
    oracle.append([e for e in es if e["dataset_root"] == str(base) and e["source"] == "autonomous"][0])
    small = [e for e in es if e["dataset_root"] != str(base)][:2]
    for group in (oracle, *[[e] for e in small]):
        root = Path(group[0]["dataset_root"])
        routes, arrays = V.plan_root(root, group)
        # Only decode files these episodes live in.
        V.decode(routes, arrays, stub)
        V.terminals(arrays, stub)
        ds = LeRobotDataset("local/test", root=root, video_backend="pyav")
        for i, arr in arrays.items():
            e = arr["e"]
            assert arr["counts"] == [e["preterminal_actions"] + 1] * 3, (i, arr["counts"])
            assert np.isfinite(arr["img"]).all()
            n = e["preterminal_actions"]
            last = n if e["source"] == "oracle" else n - 1
            for t in sorted({0, 1, n // 2, n - 1, last}):
                item = ds[e["row_start"] + t]
                assert int(item["episode_index"]) == e["physical_episode_index"] and int(item["frame_index"]) == t
                for c, cam in enumerate(V.CAMS):
                    got = arr["img"][t, c * V.DIM:c * V.DIM + 192].astype(float)
                    d = {k: np.abs(got - grid_of(ds[e["row_start"] + k], cam)).mean()
                         for k in (t - 1, t, t + 1) if 0 <= k <= last}
                    # Same frame up to decoder rounding, and never closer to a neighbour frame.
                    assert d[t] < .6 and d[t] <= min(d.values()) + 1e-3, (i, t, cam, d)
                assert np.allclose(arr["state"][t], item["observation.state"].numpy())
            if e["source"] != "oracle":
                with np.load(e["terminal_path"]) as z:
                    for c, cam in enumerate(V.CAMS):
                        assert np.array_equal(arr["img"][n, c * V.DIM:(c + 1) * V.DIM], stub([z[cam]])[0])
                    assert np.array_equal(arr["state"][n], z["state"])
            print("ROUTE_OK", i, e["source"], n + 1, flush=True)
    # 2. Real embedding equals SmolVLA's prepare_images + embed_image.
    torch.set_num_threads(4)
    emb = V.Embedder("cpu", 2)
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(str(V.B0)).eval()
    e = oracle[0]
    ds = LeRobotDataset("local/test", root=Path(e["dataset_root"]), video_backend="pyav")
    for t in (0, 100):
        item = ds[e["row_start"] + t]
        frames, batch = [], {}
        for c, cam in enumerate(V.CAMS):
            img = item["observation.images." + cam]
            frames.append((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
            batch["observation.images.camera%d" % (c + 1)] = (torch.from_numpy(frames[-1]).permute(2, 0, 1).float() / 255)[None]
        images, _ = policy.prepare_images(batch)
        with torch.inference_mode():
            ref = [policy.model.vlm_with_expert.embed_image(im).float().mean(1)[0].numpy() for im in images]
        for c in range(3):
            got = emb([frames[c]])[0].astype(np.float32)
            err = np.abs(got - ref[c]).max() / max(np.abs(ref[c]).max(), 1e-6)
            assert err < 1e-2, (t, c, err)
        print("EMBED_OK", t, flush=True)
    print("ALL_OK")


if __name__ == "__main__":
    main()
