"""Diverse-T4 copy (diverse-t4/make_collector.py lists every change): the policy stream runs through TimeWarp(SPEED[repeat]).
Source text: Round06 TRAIN collection: repeated autonomous rollouts of one policy on the same scenes.

TASK-390 2026-11-29 (Claude, user-approved option (b)). pi*0.6 gets its improvement from many
rollouts in which the same situations end in success or failure; the stock collector
(vla_lab/scripts/collect_recap_rollouts.py) seeds the policy's flow noise with the scene seed, so a
scene can only produce one trajectory. This copy of its main() changes exactly that: the scene is
reset with the TRAIN scene seed as before, and the policy noise is seeded separately with
noise_seed(seed, repeat) = 70,000,000 + 100 * seed + repeat. Everything else is the stock collector's
code path, imported unchanged (rollout with the official pre-action success check and no check after
the horizon, observation/dataset validation, manifest fields, AV1 videos, terminal observation).
Output: OUTPUT/r<repeat>/train/<task>/seed-<seed> (the stock layout under one root per repeat).
Existing complete episodes are skipped; an existing .pending stops the run for inspection.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from collect_recap_rollouts import (explicit_device, mark_completed, policy_identity, rollout, sha256,  # noqa: E402
                                    validate_observation, validate_saved_dataset, validate_seeds)
import collect_recap_rollouts as stock  # noqa: E402

NOISE_BASE = 70_000_000
SPEED = {10: 0.5, 11: 0.63, 12: 0.8, 13: 1.25, 14: 1.6, 15: 2.0}  # diverse-T4: repeat -> execution speed of the policy stream


class TimeWarp:
    """Execute the policy's own action stream at `speed` x its native rate (diverse-T4 behavior perturbation).

    Control step k shows stream time tau = k * speed. Arm targets (columns 0-13, absolute joint positions) are linearly
    interpolated between stream actions floor(tau) and floor(tau) + 1; gripper commands (14-15) come from the nearer one.
    pull(obs) returns the next stream action; it is called with the current observation whenever a new stream action is
    needed, so the policy re-plans (every n_action_steps stream actions) from the current state. speed 1 = stock rollout.
    """

    def __init__(self, pull, speed):
        if not 0.25 <= float(speed) <= 4:
            raise ValueError("speed out of range")
        self.pull, self.speed, self.stream, self.k = pull, float(speed), [], 0

    def __call__(self, obs):
        tau = self.k * self.speed
        i = int(np.floor(tau + 1e-9))
        f = tau - i
        f = 0.0 if f < 1e-9 else f
        while len(self.stream) <= i + (f > 0):
            a = np.asarray(self.pull(obs), dtype=np.float32).reshape(-1)
            if a.shape != (16,) or not np.isfinite(a).all():
                raise ValueError("Policy must produce a finite 16-D action")
            self.stream.append(a)
        out = self.stream[i].copy()
        if f > 0:
            nxt = self.stream[i + 1]
            out[:14] = ((1 - f) * self.stream[i][:14] + f * nxt[:14]).astype(np.float32)
            out[14:] = self.stream[i][14:] if f < .5 else nxt[14:]
        self.k += 1
        return out

    def describe(self):
        return {"kind": "time_warp_v1", "speed": self.speed, "control_steps": self.k, "stream_actions": len(self.stream),
                "arms": "linear interpolation of absolute joint targets 0-13", "grippers": "nearer stream action 14-15",
                "replanning": "policy queried with the current observation when the next stream action is needed"}


def noise_seed(seed, repeat):
    if not (4000 <= seed < 4050 and 0 <= repeat < 100):
        raise ValueError("TRAIN scene seed 4000-4049 and repeat 0-99 required")
    return NOISE_BASE + 100 * seed + repeat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy-path", type=Path, required=True)
    p.add_argument("--task", choices=[f"T{i}" for i in range(1, 11)], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--repeats", type=int, nargs="+", required=True)
    p.add_argument("--device", default="cuda:0", type=explicit_device)
    p.add_argument("--n-action-steps", type=int, required=True)
    args = p.parse_args()
    if not set(args.repeats) <= set(SPEED):
        p.error(f"diverse-T4 repeats must be in {sorted(SPEED)}")
    seeds = validate_seeds(args.seeds, "train")
    if not args.repeats or len(set(args.repeats)) != len(args.repeats):
        p.error("unique repeats required")
    jobs = []
    for repeat in args.repeats:
        for seed in seeds:
            final = Path(args.output).resolve() / f"r{repeat}" / "train" / args.task / f"seed-{seed}"
            pending = final.with_name(final.name + ".pending")
            if pending.exists():
                raise FileExistsError(f"interrupted episode, inspect first: {pending}")
            if final.exists():
                if not (final / "manifest.json").is_file():
                    raise FileExistsError(f"incomplete episode directory: {final}")
                continue
            jobs.append((seed, repeat, final, pending))
    identity = policy_identity(args.policy_path)
    if not jobs:
        print("RECAP_REPEATS_NOTHING_TO_DO", flush=True)
        mark_completed()
        return
    import project_paths as paths

    horizon_path = paths.ROOT / "vla_lab/eval_horizons.json"
    horizon = int(json.loads(horizon_path.read_text())[args.task])
    paths.prepare_assets()
    import pinocchio  # noqa: F401 -- must precede Isaac Sim
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    try:
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        import rby1_format as R
        import sim_env

        env = sim_env.TaskEnv(app, args.task, front_video_size=None)
        instruction = env.meta["Language Instruction"]
        arm_idx, _ = R._idx(env.names)
        policy = SmolVLAPolicy.from_pretrained(str(args.policy_path))
        policy.to(args.device).eval()
        policy.config.n_action_steps = args.n_action_steps
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(args.policy_path),
                    preprocessor_overrides={"device_processor": {"device": args.device}})
        features = {key: {"dtype": "float32", "shape": (16,), "names": R.NAMES}
                    for key in ("action", "observation.state")}
        for key, shape in R.IMAGE_SHAPES.items():
            features[f"observation.images.{key}"] = {"dtype": "video", "shape": (*shape, 3),
                                                     "names": ["height", "width", "channels"]}

        def observe():
            images, camera_times = env.capture()
            state = R.state16(env.get_q()[None], env.names)[0]
            images = {key: np.ascontiguousarray(images[cam]) for cam, key in R.CAMERA_KEYS.items()}
            validate_observation(state, images, R.IMAGE_SHAPES)
            return {"state": state, "images": images, "camera_times": np.asarray(camera_times).copy()}

        def select_action(obs):
            batch = {"observation.state": torch.from_numpy(obs["state"])[None].float(), "task": [instruction]}
            for key, image in obs["images"].items():
                batch[f"observation.images.{key}"] = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.
            with torch.inference_mode():
                return post(policy.select_action(pre(batch))).float().cpu().numpy().reshape(-1)

        for seed, repeat, final, pending in jobs:
            final.parent.mkdir(parents=True, exist_ok=True)
            pending.mkdir()
            ds = None
            try:
                env.reset(seed)
                started = time.monotonic()
                policy.reset()
                torch.manual_seed(noise_seed(seed, repeat))  # Round06: policy noise separate from the scene seed
                states, actions, targets, times = [], [], [], []
                ds = LeRobotDataset.create(repo_id=f"local/RECAP-{args.task}-{seed}-r{repeat}", root=pending / "dataset",
                         fps=R.FPS, features=features, robot_type=R.ROBOT_TYPE, video_backend="pyav",
                         vcodec="libsvtav1", image_writer_threads=3)

                def record(t, obs, action, target):
                    if t != len(actions):
                        raise ValueError("Noncontiguous action index")
                    ds.add_frame({"task": instruction, "observation.state": obs["state"].copy(), "action": action.copy(),
                                  **{f"observation.images.{k}": v for k, v in obs["images"].items()}})
                    states.append(obs["state"].copy())
                    actions.append(action.copy())
                    targets.append(target.copy())
                    times.append(obs["camera_times"].copy())

                warp = TimeWarp(select_action, SPEED[repeat])  # diverse-T4
                outcome, terminal = rollout(env, horizon, observe, warp, record, arm_idx)
                if not outcome["executed_actions"]:
                    raise ValueError("No executed action: not a valid training trajectory")
                np.savez_compressed(pending / "terminal_observation.npz", state=terminal["state"],
                                    camera_times=terminal["camera_times"], **terminal["images"])
                np.savez_compressed(pending / "execution.npz", states=np.asarray(states), actions=np.asarray(actions),
                                    simulator_targets=np.asarray(targets), camera_times=np.asarray(times))
                ds.save_episode(parallel_encoding=False)
                ds.finalize()
                validate_saved_dataset(pending / "dataset", states, actions, R.IMAGE_SHAPES)
                manifest = {"schema_version": 1, "episode_id": f"recap-train-{args.task}-seed-{seed}-r{repeat}",
                            "task": args.task, "seed": seed, "split": "train", "train_eligible": True,
                            "repeat": repeat, "noise_seed": noise_seed(seed, repeat),
                            "instruction": instruction, "action_source": "autonomous_policy", "policy": identity,
                            "dataset": "dataset", "episode_index": 0, "actor_frame_indices": [0, len(actions)],
                            "index_semantics": "half-open range; dataset index = frame_index; no terminal actor row",
                            "terminal_observation": "terminal_observation.npz", "execution": "execution.npz",
                            "horizon": horizon, "fps": R.FPS, "n_action_steps": policy.config.n_action_steps,
                            "wall_seconds": time.monotonic() - started, "scene_sha256": sha256(env.scene),
                            "policy_device": args.device,
                            "self_collision": env.self_collision, "physics_dt": sim_env.PHYSICS_DT,
                            "camera_paths": sim_env.CAMERA_PATHS,
                            "success_label_source": "success_original", "outcome_semantics": "official pre-action check; no check after horizon",
                            "joint_names": list(env.names), "action_names": R.NAMES, "camera_keys": R.CAMERA_KEYS,
                            "mapping": "policy float32 16D postprocessed; first14 absolute arms; right/left >0.5 open; finger_step then apply",
                            "camera_processing": "TaskEnv.capture already rotates left; no additional adaptation",
                            "sources_sha256": {str(path.relative_to(paths.ROOT)): sha256(path) for path in
                                (horizon_path, Path(stock.__file__).resolve(), Path(sim_env.__file__).resolve(),
                                 Path(R.__file__).resolve(), paths.ROOT / "vla_lab/scripts/eval_smolvla.py")},
                            "repeat_collector_sha256": sha256(Path(__file__).resolve()), "behavior_perturbation": warp.describe(), **outcome}
                (pending / "manifest.json").write_text(json.dumps(manifest, indent=2))
                ds.stop_image_writer()
                ds = None
                pending.rename(final)
                print("DIVERSE_EPISODE", json.dumps({"path": str(final), "repeat": repeat, "speed": SPEED[repeat], **outcome}), flush=True)
            except Exception as exc:
                (pending / "error.json").write_text(json.dumps({"seed": seed, "repeat": repeat, "task": args.task,
                    "usable": False, "error": repr(exc), "traceback": traceback.format_exc()}))
                raise
            finally:
                if ds is not None:
                    ds.stop_image_writer()
                    ds.finalize()
        mark_completed()
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
