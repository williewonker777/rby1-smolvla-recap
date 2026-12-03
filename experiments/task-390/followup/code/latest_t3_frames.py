"""Extract exact TRAIN-only RGB witnesses around measured T3 grasp commands."""
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

E = Path(__file__).resolve().parents[2]
S = E/"followup"
O = E/"next-round/diagnostic/latest-t3-visual"
RECEIPT = S/"next-behavior/full-task-receipts/T3.json"
POLICY = "a0f4e44b77334fdea30381b791d1f224b4429f5afd7b48b61b609ff650655968"
ANNOTATIONS = ("pre-close", "close+16", "close+48", "release+5", "end-1")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def selected_frames(path, requested, width, height):
    found = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i == 0:
                origin = frame.time
            if i in requested:
                if abs(frame.time-origin-i/15) > 1e-4:
                    raise ValueError("video timestamp does not match 15Hz action index")
                rgb = Image.fromarray(frame.to_ndarray(format="rgb24"))
                found[i] = np.asarray(rgb.resize((width, height), Image.Resampling.LANCZOS))
            if i == max(requested):
                break
    if set(found) != set(requested):
        raise ValueError("wrong requested frame count or RGB shape")
    return np.stack([found[t] for t in requested])


def action_anchors(actions):
    closed = actions[:, 15] <= .5  # the official strict >.5 means open
    idx = np.flatnonzero(np.r_[True, closed[1:] != closed[:-1], True])
    attempt = next((int(a), int(b)) for a, b in zip(idx[:-1], idx[1:], strict=True) if closed[a] and b-a >= 40)
    first, release = attempt
    requested = (first-3, first+16, first+48, release+5, len(actions)-1)
    if not (min(requested) >= 0 and list(requested) == sorted(set(requested)) and max(requested) < len(actions)):
        raise ValueError("ambiguous requested original frame timing")
    return attempt, requested


def main():
    o = json.loads(RECEIPT.read_text())
    eps = sorted(o["episodes"], key=lambda r: r["seed"])
    if [e["seed"] for e in eps] != list(range(4030, 4035)):
        raise ValueError("not the separately metered complete latest T3 TRAIN group")
    O.mkdir(exist_ok=True)
    specs = {"front": (260, 195), "left": (180, 240)}
    boards = {k: Image.new("RGB", (w*len(ANNOTATIONS), (h+25)*len(eps)), "#172332") for k, (w, h) in specs.items()}
    results = []
    for i, entry in enumerate(eps):
        p = Path(entry["episode_dir"])
        m = json.loads((p/"manifest.json").read_text())
        execution = p/"execution.npz"
        if not (entry["split"] == m["split"] == "train" and entry["task"] == m["task"] == "T3"
                and entry["original_success"] is m["success_original"] is False
                and entry["behavior_policy_sha256"] == m["policy"]["sha256"] == POLICY
                and entry["actions"] == m["horizon"] == 760 and sha(execution) == entry["execution_sha256"]
                and sha(p/"manifest.json") == entry["manifest_sha256"]):
            raise ValueError("unexpected unmetered, eval or changed episode")
        with np.load(execution, allow_pickle=False) as trace:
            a = trace["actions"]
            if a.shape != (760, 16) or not np.isfinite(a).all():
                raise ValueError("bad physical action record")
            attempt, requested = action_anchors(a)
        videos = {}
        for cam, (w, h) in specs.items():
            [video] = (p/"dataset/videos"/f"observation.images.{cam}").rglob("*.mp4")
            frames = selected_frames(video, requested, w, h)
            board = boards[cam]
            drawer = ImageDraw.Draw(board)
            for j, (rgb, frame, role) in enumerate(zip(frames, requested, ANNOTATIONS, strict=True)):
                origin = (j*w, i*(h+25))
                board.paste(Image.fromarray(rgb), origin)
                drawer.text((origin[0]+5, origin[1]+h+5), f"{entry['seed']}  {role}  t={frame}", fill="white")
            videos[cam] = {"path": str(video), "sha256": sha(video), "frame_display_sha256": hashlib.sha256(frames.tobytes()).hexdigest()}
        results.append(dict(seed=entry["seed"], first_sustained_closed_begin=attempt[0], first_sustained_closed_end_excluded=attempt[1],
                            exact_pre_action_frames=dict(zip(ANNOTATIONS, requested, strict=True)), input_videos=videos))
    outputs = {}
    for cam, board in boards.items():
        path = O/f"original-{cam}-5-seeds.jpg"
        with path.open("xb") as out:
            board.save(out, format="JPEG", quality=94)
        outputs[path.name] = sha(path)
    with (O/"frame-index.json").open("x") as dest:
        json.dump(dict(kind="train-only-t3-original-observation-witness-v1", outputs_sha256=outputs,
                       official_meters_receipt_sha256=sha(RECEIPT), policy=POLICY, frames=results,
                       train_only=True, new_training_rows=0, no_physics_pose_inference=True),
                  dest, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
