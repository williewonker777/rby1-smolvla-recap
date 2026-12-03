"""Frozen CPU action diagnostic on six genuinely repaired TRAIN state forks.

This never updates a checkpoint, fits a model, or reads behavioral evaluation
seeds or scores. Action errors are diagnostic, not a surrogate promotion gate.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np


E = Path(__file__).resolve().parents[2]
S = E/"followup"
D = E/"round-01"
N = E/"next-round"
W = (E/"../../workspaces/task-387-rby1-smolvla-recap").resolve()
OUT = S/"actor-correction-probe"
REG = OUT/"registration.json"
ARM_SEEDS = (3119, 7231)
WINDOWS = (10, 25, 50)
VIEWS = ("front", "left", "right")
POINTS = ("at_fork", "preceding_50_grid")
MODELS = {
    "B0": (W/"runs/B0-oracle-25000/checkpoints/025000/pretrained_model", ("none",)),
    "R1": (W/"runs/recap-pair/R1/deploy/pretrained_model", ("positive",)),
    "anchor": (E/"anchor-ready/deploy/pretrained_model", ("positive",)),
    "R3": (D/"specialist-ready/deploy/pretrained_model", ("positive", "none", "negative")),
}
IDENTITIES = {
    "B0": "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33",
    "R1": "c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061",
    "R3": "a0f4e44b77334fdea30381b791d1f224b4429f5afd7b48b61b609ff650655968",
}
ANCHOR_MODEL = "f511d2dcbd2b859e6f64b018ff9eb6cffa1864e6a460c272768d052bc28eac2f"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def save_once(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def observed_forks():
    receipt_paths = [
        (D.parent/"branch-index.json", ("T3", 4020)), (D.parent/"branch-index.json", ("T9", 4025)),
        (S/"audited/t4-contact-calibrated-4025.json", ("T4", 4025)),
        (S/"audited/t5-partial-door-4026.json", ("T5", 4026)),
        (S/"audited/t6-release-slip-4025.json", ("T6", 4025)),
        (N/"pilot-repair-4030-audit.json", ("T4", 4030)),
    ]
    trained = {x["dataset_root"] for x in load(D/"corpus.json")["episodes"]}
    out = []
    for path, family in receipt_paths:
        receipt = load(path)
        if path.name == "branch-index.json":
            [r] = [r for r in receipt["records"] if (r["task"], r["seed"]) == family and r["success_original"]]
            child = Path(r["path"])
            files = r["all_files_sha256"]
        else:
            r = receipt
            child = Path(r["child"])
            files = r["files_sha256"]
        parent = Path(r["parent"])
        cut = r["cut"]
        c, p = load(child/"manifest.json"), load(parent/"manifest.json")
        need((p["task"], p["seed"]) == (c["task"], c["seed"]) == family and
             p["split"] == c["split"] == "train" and p["action_source"] == "autonomous_policy" and
             4020 <= p["seed"] < 4050 and not p["success_original"] and c["success_original"] and
             c["no_reset_after_takeover"] and c["prefix_actions"] == cut and
             c["parent_manifest_sha256"] == sha(parent/"manifest.json") and
             c["parent_execution_sha256"] == sha(parent/"execution.npz") and
             files["manifest.json"] == sha(child/"manifest.json") and
             files["execution.npz"] == sha(child/"execution.npz") and r["teacher_actions"] >= max(WINDOWS),
             "not an audited actual repair of an original TRAIN failure")
        seen = str(child/"dataset") in trained
        need(seen == (path.name == "branch-index.json"), "seen/unseen intervention provenance changed")
        videos = sorted((parent/"dataset/videos").rglob("*.mp4"))
        need(len(videos) == 3 and {k.parents[1].name.split(".")[-1] for k in videos} == set(VIEWS),
             "not the original three cameras")
        linked = [parent/"manifest.json", parent/"execution.npz", child/"manifest.json", child/"execution.npz",
                  parent/"dataset/data/chunk-000/file-000.parquet", *videos]
        out.append(dict(task=family[0], seed=family[1], parent=str(parent), child=str(child), frame=cut,
                       preceding_50_grid=cut//50*50, offset_in_50_grid=cut%50,
                       in_R3_policy_training=seen, audit=str(path), audit_sha=sha(path),
                       input_sha256={str(x): sha(x) for x in linked}, action_semantics="pre-action fork from parent recording"))
    return out


def binding():
    from collect_recap_rollouts import policy_identity
    models = {}
    for name, (path, variants) in MODELS.items():
        identity = policy_identity(path)
        model_sha = sha(path/"model.safetensors")
        need(identity["sha256"] == IDENTITIES[name] if name in IDENTITIES else model_sha == ANCHOR_MODEL,
             "changed frozen compared policy " + name)
        models[name] = {"identity": identity, "model_sha256": model_sha, "variants": list(variants)}
    return {
        "kind": "frozen-cpu-training-fork-action-diagnostic-v1", "source_sha256": sha(Path(__file__)),
        "round01_train_corpus_sha256": sha(D/"corpus.json"), "noise_seeds": list(ARM_SEEDS), "windows": list(WINDOWS),
        "all_train_only": True, "no_policy_performance_claim": True, "observation_cameras": list(VIEWS), "points": list(POINTS),
        "policy_models": models, "forks": observed_forks(),
        "primary": "first 25 actions, 14 arms separately from the strict >0.5 grip bits. "
                   "Same R3 weights positive vs no/negative prompt; then native models. "
                   "Equal weight per fork and per fixed noise sample.",
        "schedule_contrast": "Original-parent preceding 50-step query versus exact shared fork query. "
                             "Compare the same actual first min(25, 50 - fork offset) teacher actions. "
                             "No new observation is claimed within a deployed chunk.",
        "stop_rule": "no model selection/retraining from these errors; hypotheses only; leave official pipeline unchanged",
    }


def source(fork):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    p, c, t = Path(fork["parent"]), Path(fork["child"]), fork["frame"]
    with np.load(p/"execution.npz", allow_pickle=False) as x, np.load(c/"execution.npz", allow_pickle=False) as y:
        need(np.array_equal(x["states"][:t+1], y["states"][:t+1]) and
             np.array_equal(x["actions"][:t], y["actions"][:t]) and
             np.array_equal(x["simulator_targets"][:t], y["simulator_targets"][:t]), "changed action or state before the fork")
        query_points = (t, fork["preceding_50_grid"])
        states = [x["states"][frame].copy() for frame in query_points]
        pasts = [x["actions"][frame:frame+50].copy() for frame in query_points]
        repairs = [y["actions"][frame:frame+50].copy() for frame in query_points]
        need(not np.array_equal(pasts[0], repairs[0]) and np.isin(repairs[0][:, 14:], (0, 1)).all(),
             "missing actual changed physical teacher actions")
    ds = LeRobotDataset("local/critic-actor-fork-diagnostic", root=p/"dataset", video_backend="pyav")
    task = load(p/"manifest.json")["instruction"]
    out = []
    for role, frame, state, past, repair in zip(POINTS, query_points, states, pasts, repairs, strict=True):
        need(past.shape == repair.shape == (50, 16) and np.isfinite(past).all()
             and np.isfinite(repair).all(), "missing actual fork actions")
        row = ds[frame]
        need(row["task"] == task and int(row["frame_index"]) == frame and int(row["episode_index"]) == 0 and
             np.array_equal(row["observation.state"].numpy(), state), "different original source observation")
        observation = {"observation.state": row["observation.state"], "task": task}
        for view in VIEWS:
            name = "observation.images." + view
            obs = row[name]
            need(obs.ndim == 3 and obs.shape[0] == 3 and torch.isfinite(obs).all(), "bad source image")
            observation[name] = obs
        out.append((role, frame, observation, past, repair))
    return out


def view_processor(processor, native, variant):
    from recap_processor import PositiveAdvantageStep
    step_count = sum(isinstance(s, PositiveAdvantageStep) for s in processor.steps)
    need(step_count == int(native == "positive"), "unexpected native conditioning")
    if variant == native:
        return processor
    clone = copy.copy(processor)
    clone.steps = [s for s in processor.steps if not isinstance(s, PositiveAdvantageStep)]
    need(len(clone.steps) == len(processor.steps)-1, "counterfactual changed more than one deployment step")
    return clone


def metrics(candidate, original, repair, k):
    a, p, r = [x[:k].astype(np.float64) for x in (candidate, original, repair)]
    need(a.shape == p.shape == r.shape == (k, 16), "wrong calibrated action prefix")
    direction = r[:, :14] - p[:, :14]
    size = float((direction*direction).sum())
    rmse_repair = float(np.sqrt(np.mean((a[:, :14] - r[:, :14])**2)))
    rmse_original = float(np.sqrt(np.mean((a[:, :14] - p[:, :14])**2)))
    # Simulator thresholds continuous policy floats, including recorded failed parents.
    act_grip, old_grip, fix_grip = [x[:, 14:] > .5 for x in (a, p, r)]
    return {
        "arm_RMSE_to_success_rad": rmse_repair,
        "arm_RMSE_to_failed_parent_rad": rmse_original,
        "arm_parent_vs_teacher_RMSE_rad": float(np.sqrt(np.mean(direction**2))),
        "teacher_direction_projection": (float(np.vdot(a[:, :14]-p[:, :14], direction))/size if size > 1e-8 else None),
        "repair_grip_mismatch_count": int(np.sum(act_grip != fix_grip)),
        "failed_parent_grip_mismatch_count": int(np.sum(act_grip != old_grip)),
        "teacher_vs_parent_grip_difference_count": int(np.sum(fix_grip != old_grip)),
    }


def sample(reg):
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_files_only=True)
    sources = [(fk, *point) for fk in reg["forks"] for point in source(fk)]
    noise = torch.stack([torch.randn((50, 32), generator=torch.Generator().manual_seed(s)) for s in ARM_SEEDS])
    entries, data = [], {}
    for name, (path, variants) in MODELS.items():
        model = SmolVLAPolicy.from_pretrained(str(path)).to("cpu").eval()
        need(not next(model.parameters()).is_cuda and model.config.max_action_dim == 32
             and model.config.n_action_steps == model.config.chunk_size == 50, "not original CPU equivalent geometry")
        pre, post = make_pre_post_processors(model.config, pretrained_path=str(path),
                                             preprocessor_overrides={"device_processor": {"device": "cpu"}})
        for fk, role, frame, observation, orig, rep in sources:
            normalized_hash = None
            offset = fk["frame"]-frame
            k_shared = min(25, 50-fk["offset_in_50_grid"])
            for j, tag in enumerate(variants):
                p = view_processor(pre, variants[0], tag)
                tasks = observation["task"]
                if tag == "negative":
                    tasks += "\nAdvantage: negative"
                batch = p({**{k: torch.stack([v.clone() for _ in ARM_SEEDS])
                              for k, v in observation.items() if k != "task"}, "task": [tasks]*len(ARM_SEEDS)})
                text = tokenizer.decode(batch["observation.language.tokens"][0], skip_special_tokens=True)
                want = (observation["task"] if tag == "none" else
                        f"{observation['task']}\nAdvantage: {tag}")
                need(text.strip() == want, "unexpected decoded conditioning")
                state = batch["observation.state"].detach().cpu().numpy()
                state_hash = hashlib.sha256(state.tobytes()).hexdigest()
                if j == 0:
                    normalized_hash = state_hash
                need(state_hash == normalized_hash, "conditioning changed numeric inputs")
                model.reset()
                with torch.inference_mode():
                    pred = post(model.predict_action_chunk(batch, noise=noise.clone())).detach().cpu().numpy()
                need(pred.shape == (len(ARM_SEEDS), 50, 16) and np.isfinite(pred).all(), "invalid real CPU actions")
                label = f"{name}_{tag}_{fk['task']}_{fk['seed']}_{role}"
                data[label] = pred
                for noise_ix, noise_seed in enumerate(ARM_SEEDS):
                    entries.append({"task": fk["task"], "seed": fk["seed"], "seen_by_R3": fk["in_R3_policy_training"], "point": role,
                                    "query_frame": frame, "teacher_onset_offset": offset, "shared_postfork_actions": k_shared,
                                    "noise_seed": noise_seed, "policy": name, "condition": tag,
                                    "token_text": text, "state_sha256": state_hash,
                                    "action_sha256": hashlib.sha256(pred[noise_ix].tobytes()).hexdigest(),
                                    "schedule_aligned": metrics(pred[noise_ix, offset:], orig[offset:], rep[offset:], k_shared),
                                    "windows": {str(k): metrics(pred[noise_ix], orig, rep, k) for k in WINDOWS}})
            print("CPU_FORK", name, fk["task"], fk["seed"], role, flush=True)
        del model, pre, post, p
        gc.collect()
    action_file = OUT/"cpu-actions.npz"
    with action_file.open("xb") as out:
        np.savez_compressed(out, **data)
    return {"kind": "actual-frozen-cpu-train-action-results-v1", "registration_sha256": sha(REG),
            "action_file_sha256": sha(action_file), "actor_updates": 0, "policy_eval_used": False,
            "cases": entries, "limitation": "Observed one exact TRAIN fork at a time; "
                        "teacher/parent future observations diverge. CPU open-loop actions are not policy success."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "sample"))
    kind = p.parse_args().mode
    if kind == "register":
        OUT.mkdir(exist_ok=True)
        save_once(REG, binding())
        print("REGISTERED_ACTOR_TRAIN_FORKS", sha(REG))
    else:
        reg = load(REG)
        need(reg == binding(), "registered source files changed")
        result_file = OUT/"results.json"
        need(not result_file.exists() and not (OUT/"cpu-actions.npz").exists(), "one registered diagnostic only")
        save_once(result_file, sample(reg))
        print("ACTOR_TRAIN_FORK_RESULTS", sha(result_file))


if __name__ == "__main__":
    main()
