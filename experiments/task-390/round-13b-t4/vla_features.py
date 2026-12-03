"""Round13b-T4 copy of round-12-iter/vla_features.py (round-13b-t4/make_copies.py lists every change).
Source text: Round12-iter copy of round-11-iter/vla_features.py (round-12-iter/make_copies.py lists every change).
Source text: Round11-iter copy of round-08-t10/vla_features.py (round-11-iter/make_copies.py lists every change).
Source text: Round08-T10 copy of round-06-repeat/vla_features.py (round-08-t10/make_copies.py lists every change).
Source text: Round06 copy of round-04p-paper/vla_features.py (round-06-repeat/make_copies.py lists every change).
Source text: Round04p critic inputs: SmolVLA's own image embeddings instead of 8x8 pixels (paper item 2).

pi*0.6 trains its value function from a VLM (Sec. V-C). Here every corpus observation
(all actor frames plus the terminal observation) and camera (front, left, right) goes
through the frozen SmolVLM vision encoder + connector of B0, after SmolVLA's own image
preprocessing (resize_with_pad to 512x512 with pad 0, [0,1] -> [-1,1]). B0 was trained
with train_expert_only/freeze_vision_encoder, and its 198 vision/connector tensors are
bitwise equal to smolvla_base's. The 64 output tokens are mean-pooled to 960 values.

Each physical video is decoded once in PTS order (same routing and frame-count checks
as iter_recap_value.cache). Roots are processed one at a time, so a restart skips
episodes whose file is complete and bound to the exact corpus record.
Output <key>.npz: img [n+1, 2880] float16 (front|left|right), state [n+1, 16] float32,
binding = the physical identity JSON below. The key ignores corpus-specific fields such as
episode_index, so a rebuilt corpus reuses every unchanged episode. Never trains or evaluates.
"""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
B0 = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
B0_SHA = "8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3"
CORPUS = HERE / "corpus.json"
CORPUS_SHA = "f303cf300557c23af6635043a1b601a151984a0b9e41e23f670dace41cb97461"
CAMS = ("front", "left", "right")
DIM = 960
FPS = 15


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


IDENTITY = ("dataset_root", "physical_episode_index", "row_start", "row_count", "preterminal_actions",
            "source", "numeric_sha256", "terminal_path", "terminal_sha256", "video_sha256")


def binding(e):
    return json.dumps({k: e.get(k) for k in IDENTITY}, sort_keys=True)


def feature_path(root, e):
    return Path(root) / (hashlib.sha256(binding(e).encode()).hexdigest()[:32] + ".npz")


def complete(dest, e):
    if not dest.exists():
        return False
    with np.load(dest, allow_pickle=False) as z:
        n = e["preterminal_actions"] + 1
        return (str(z["binding"]) == binding(e) and z["img"].shape == (n, 3 * DIM)
                and z["state"].shape == (n, 16) and np.isfinite(z["img"]).all())


class Embedder:
    """SmolVLA image path only: prepare_images preprocessing + vlm_with_expert.embed_image."""

    def __init__(self, device, batch):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, resize_with_pad
        need(sha(B0 / "model.safetensors") == B0_SHA, "B0 weights changed")
        policy = SmolVLAPolicy.from_pretrained(str(B0))
        policy.eval()
        need(tuple(policy.config.resize_imgs_with_padding) == (512, 512), "unexpected SmolVLA image size")
        self.vlm = policy.model.vlm_with_expert
        self.vlm.to(device)
        self.vlm.eval()
        self.torch, self.resize, self.device, self.batch = torch, resize_with_pad, device, batch
        self.images = 0

    def __call__(self, frames):
        torch = self.torch
        out = []
        for k in range(0, len(frames), self.batch):
            x = torch.from_numpy(np.stack(frames[k:k + self.batch])).to(self.device)
            need(x.dtype == torch.uint8 and x.ndim == 4 and x.shape[-1] == 3, "frames must be HWC uint8")
            x = x.permute(0, 3, 1, 2).float() / 255
            x = self.resize(x, 512, 512, pad_value=0) * 2.0 - 1.0
            with torch.inference_mode():
                tokens = self.vlm.embed_image(x)
            need(tokens.ndim == 3 and tokens.shape[-1] == DIM, "unexpected image embedding shape")
            pooled = tokens.float().mean(1)
            need(bool(torch.isfinite(pooled).all()), "nonfinite image embedding")
            out.append(pooled.cpu().numpy().astype(np.float16))
            self.images += len(x)
        return np.concatenate(out)


def plan_root(root, episodes):
    import pyarrow.parquet as pq
    metas = {r["episode_index"]: r for f in (root / "meta/episodes").rglob("*.parquet")
             for r in pq.read_table(f).to_pylist()}
    numeric = {}
    for f in (root / "data").rglob("*.parquet"):
        d = pq.read_table(f, columns=["index", "episode_index", "frame_index", "observation.state"]).to_pydict()
        for j, idx in enumerate(d["index"]):
            numeric[idx] = (d["episode_index"][j], d["frame_index"][j], d["observation.state"][j])
    routes, arrays = defaultdict(list), {}
    for e in episodes:
        i, n = e["episode_index"], e["preterminal_actions"]
        physical = n + int(e["source"] == "oracle")
        state = np.zeros((n + 1, 16), np.float32)
        for t in range(physical):
            ep, frame, s = numeric[e["row_start"] + t]
            need(ep == e["physical_episode_index"] and frame == t, f"numeric join {i}:{t}")
            state[t] = s
        img = np.full((n + 1, 3 * DIM), np.nan, np.float16)
        arrays[i] = dict(e=e, img=img, state=state, physical=physical, counts=[0, 0, 0])
        meta = metas[e["physical_episode_index"]]
        for c, cam in enumerate(CAMS):
            key = "videos/observation.images." + cam
            path = (root / "videos" / ("observation.images." + cam)
                    / f"chunk-{meta[key + '/chunk_index']:03d}" / f"file-{meta[key + '/file_index']:03d}.mp4")
            begin = round(meta[key + "/from_timestamp"] * FPS)
            routes[path].append((begin, begin + physical, i, c))
    return routes, arrays


def decode(routes, arrays, embed):
    import av
    for path, spans in sorted(routes.items()):
        spans.sort()
        cursor, pending = 0, []

        def flush():
            if pending:
                feats = embed([p[3] for p in pending])
                for (i, t, c, _), f in zip(pending, feats, strict=True):
                    arrays[i]["img"][t, c * DIM:(c + 1) * DIM] = f
                    arrays[i]["counts"][c] += 1
                pending.clear()

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                need(frame.pts is not None, "missing video PTS")
                at = float(frame.pts * frame.time_base) * FPS
                idx = round(at)
                need(abs(at - idx) <= .01, "video not aligned to 15 fps")
                while cursor < len(spans) and idx >= spans[cursor][1]:
                    cursor += 1
                if cursor == len(spans):
                    break
                start, end, i, c = spans[cursor]
                if idx < start:
                    continue
                pending.append((i, idx - start, c, frame.to_ndarray(format="rgb24")))
                if len(pending) >= 256:
                    flush()
        flush()


def terminals(arrays, embed):
    rows = [a for a in arrays.values() if a["e"]["source"] != "oracle"]
    for c, cam in enumerate(CAMS):
        frames, owners = [], []
        for a in rows:
            e = a["e"]
            need(sha(e["terminal_path"]) == e["terminal_sha256"], f"terminal changed {e['episode_index']}")
            with np.load(e["terminal_path"], allow_pickle=False) as z:
                frames.append(np.array(z[cam], copy=True))
                if c == 0:
                    a["state"][e["preterminal_actions"]] = np.asarray(z["state"], np.float32)
            owners.append(a)
        if frames:
            for a, f in zip(owners, embed(frames), strict=True):
                a["img"][a["e"]["preterminal_actions"], c * DIM:(c + 1) * DIM] = f
                a["counts"][c] += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "vla-features")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit-roots", type=int, default=0, help="test only: process the first N small roots")
    a = p.parse_args()
    need(sha(CORPUS) == CORPUS_SHA, "corpus changed")
    corpus = json.loads(CORPUS.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for e in corpus["episodes"]:
        if not complete(feature_path(a.output, e), e):
            groups[e["dataset_root"]].append(e)
    roots = sorted(groups, key=lambda r: -len(groups[r]))
    if a.limit_roots:
        roots = sorted(groups, key=lambda r: len(groups[r]))[:a.limit_roots]
    print("PENDING_EPISODES", sum(len(groups[r]) for r in roots), "ROOTS", len(roots), flush=True)
    if not roots:
        print("FEATURES_DONE", len(corpus["episodes"]), flush=True)
        return
    embed = Embedder(a.device, a.batch)
    t0 = time.time()
    base_root = Path(corpus["episodes"][0]["dataset_root"])
    for number, root in enumerate(roots):
        root = Path(root)
        if root == base_root:
            for path, want in corpus["base_video_sha256"].items():
                need(sha(root / path) == want, f"base video changed {path}")
        for e in groups[str(root)]:
            for path, want in e.get("video_sha256", {}).items():
                need(sha(root / path) == want, f"rollout video changed {root / path}")
        routes, arrays = plan_root(root, groups[str(root)])
        decode(routes, arrays, embed)
        terminals(arrays, embed)
        for i, arr in arrays.items():
            e = arr["e"]
            need(arr["counts"] == [e["preterminal_actions"] + 1] * 3 if e["source"] != "oracle"
                 else arr["counts"] == [arr["physical"]] * 3, f"frame count mismatch {i}: {arr['counts']}")
            need(np.isfinite(arr["img"]).all() and np.isfinite(arr["state"]).all(), f"unfilled features {i}")
            dest = feature_path(a.output, e)
            tmp = dest.with_name(dest.stem + ".tmp.npz")
            np.savez(tmp, img=arr["img"], state=arr["state"], binding=binding(e))
            tmp.rename(dest)
        rate = embed.images / max(time.time() - t0, 1e-9)
        print("ROOT_DONE", number + 1, len(roots), len(arrays), f"{rate:.1f} img/s", flush=True)
    if not a.limit_roots:
        missing = [e["episode_index"] for e in corpus["episodes"]
                   if not complete(feature_path(a.output, e), e)]
        need(not missing, f"incomplete features: {missing[:5]}")
        print("FEATURES_DONE", len(corpus["episodes"]), "images", embed.images, flush=True)


if __name__ == "__main__":
    main()
