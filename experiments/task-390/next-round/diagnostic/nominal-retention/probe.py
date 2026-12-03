"""Nominal TRAIN behavior retention at the unchanged 50-action decision clock.

Compares frozen policies on actual successful *recorded training* rollouts.
No simulator, training, official evaluation data, scores, or outcome inference.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

H = Path(__file__).resolve().parent
N = H.parents[1]
E = N.parent
sys.path.insert(0, str(E/"followup/code"))
import diagnose_actor_corrections as c

REG = H/"registration.json"
TASKS = tuple(f"T{i}" for i in range(1, 11))
NOISE = (3119, 7231)
MODELS = {
    "B0": (c.MODELS["B0"][0], "none"),
    "R3": (c.MODELS["R3"][0], "positive"),
    "R4": (N/"specialist-ready/deploy/pretrained_model", "positive"),
}
SPLITS = ("archived_B0_success", "latest_R3_success")
WINDOWS = (25, 50)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def training_cases():
    registry = c.load(N/"specialist-source-registry.json")
    corpus = c.load(N/"corpus.json")
    need(corpus["production_complete"] and registry["all_train_only"] and registry["train_episodes"] == 874,
         "complete registered training corpus required")
    es = corpus["episodes"]
    old, latest = defaultdict(list), []
    for e in es:
        if not (e["source"] == "autonomous" and e["success"]):
            continue
        if 4000 <= e["seed"] <= 4019 and e.get("policy_sha256") == c.IDENTITIES["B0"]:
            old[e["task"]].append(e)
        if e["calibration"] and 4030 <= e["seed"] <= 4034:
            latest.append(e)
    groups = [
        [(SPLITS[0], e) for t in TASKS for e in sorted(old[t], key=lambda z: z["seed"])[:2]],
        [(SPLITS[1], e) for e in latest],
    ]
    need([len(g) for g in groups] == [20, 21], "unexpected reference coverage")
    all_cases = []
    for g in groups:
        for partition, e in g:
            t, seed, length = e["task"], e["seed"], e["preterminal_actions"]
            if partition == SPLITS[0]:
                p = c.W/f"datasets/recap_rollouts/D1/train/{t}/seed-{seed}"
                raw_id = c.IDENTITIES["B0"]
            else:
                p = Path(e["dataset_root"]).parent
                raw_id = c.IDENTITIES["R3"]
            m = c.load(p/"manifest.json")
            need(m["split"] == "train" and m["train_eligible"] and m["success_original"] is True
                 and m["action_source"] == "autonomous_policy" and m["task"] == t and m["seed"] == seed
                 and m["policy"]["sha256"] == raw_id and m["executed_actions"] == length
                 and m["n_action_steps"] == 50 and c.sha(p/"manifest.json") == e["source_manifest_sha256"],
                 "case is not an original recorded successful TRAIN rollout")
            frames = (0, length//100*50)
            need(frames[1] >= 50 and frames[1]+50 <= length, "not enough unpadded physical controls after the query")
            videos = sorted((p/"dataset/videos").rglob("*.mp4"))
            need(len(videos) == 3, "all recorded camera views required")
            files = [p/"manifest.json", p/"execution.npz", p/"dataset/data/chunk-000/file-000.parquet", *videos]
            all_cases.append(dict(task=t, seed=seed, split=partition, parent=str(p), frames=list(frames),
                                  input_sha256={str(f): c.sha(f) for f in files}))
    return all_cases


def binding():
    from collect_recap_rollouts import policy_identity
    la = c.load(N/"candidate-lineage-attestation.json")
    origin = Path(la["source_registry"])
    registered = c.load(origin)["verified_policy_identity"]
    need(c.sha(origin) == la["source_registry_sha256"], "R4 source registry changed")
    p = {}
    for name, (path, tag) in MODELS.items():
        model = policy_identity(path)
        if name == "R4":
            need(la["verified"] and la["all_train_only"] and
                 model["files_sha256"]["model.safetensors"] == la["candidate_sha256"] and
                 model["path"] == registered["path"] and model["files_sha256"] == dict(registered["files"]),
                 "wrong R4 training checkpoint")
        else:
            need(model["sha256"] == c.IDENTITIES[name], "wrong immutable comparison policy")
        p[name] = dict(model=model, conditioning=tag)
    return dict(kind="train-only-nominal-retention-stock-clock-v1", source_sha256=c.sha(Path(__file__)),
                helper_sha256=c.sha(Path(c.__file__)), cases=training_cases(), policies=p, noise_seeds=list(NOISE),
                cohort_sha256=c.sha(N/"corpus.json"), lineage_sha256=c.sha(N/"candidate-lineage-attestation.json"),
                scope="2 fixed archived original B0 positives per task (seeds sorted); plus all 21 latest R3 positives, separately summarized.",
                sampling="two true clock frames (0 and midpoint rounded down to 50), both with 50 original actions available",
                primary="per-task macro at first25 arms RMSE vs actually applied successful original commands. Same vision and noise across arms.",
                no_heldout_data=True, models_frozen=True, no_training=True)


def source(case, with_image):
    p = Path(case["parent"])
    with np.load(p/"execution.npz", allow_pickle=False) as x:
        acts, states = x["actions"], x["states"]
        need(acts.shape == states.shape == (len(acts), 16) and np.isfinite(acts).all(), "not actual physical rows")
    task = c.load(p/"manifest.json")["instruction"]
    result = []
    if with_image:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/nominal-retention", root=p/"dataset", video_backend="pyav")
    for frame in case["frames"]:
        target = acts[frame:frame+50]
        need(target.shape == (50,16), "target includes nonexistent padded action")
        observation = None
        if with_image:
            v = ds[frame]
            need(int(v["episode_index"]) == 0 and int(v["frame_index"]) == frame and v["task"] == task
                 and np.array_equal(v["observation.state"].numpy(), states[frame]), "recorded views misaligned")
            observation = {k:v[k] for k in ("observation.state", *(f"observation.images.{i}" for i in c.VIEWS))}
        result.append((frame, observation, target, task))
    return result


def measure(a, b, k):
    x, y = a[:k].astype(np.float64), b[:k].astype(np.float64)
    need(x.shape == y.shape == (k,16) and np.isfinite(x).all() and np.isfinite(y).all(), "bad physical prediction")
    return [float(np.linalg.norm(x[:,:14]-y[:,:14])/np.sqrt(k*14)),
            float(np.mean((x[:,14:] > .5) != (y[:,14:] > .5)))]


def key(arm, case, t):
    return f"{arm}_{case['task']}_{case['seed']}_{t}"


def run(r):
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    noise = torch.stack([torch.randn((50,32), generator=torch.Generator().manual_seed(k)) for k in NOISE])
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_files_only=True)
    inputs = [(case, *row) for case in r["cases"] for row in source(case, True)]
    predictions, reported = {}, []
    for arm, (path, tag) in MODELS.items():
        mdl = SmolVLAPolicy.from_pretrained(str(path)).to("cpu").eval()
        need(not next(mdl.parameters()).is_cuda and mdl.config.n_action_steps == mdl.config.chunk_size == 50
             and mdl.config.max_action_dim == 32, "different deployment geometry")
        pre, post = make_pre_post_processors(mdl.config, pretrained_path=str(path),
                                             preprocessor_overrides={"device_processor":{"device":"cpu"}})
        for case, t, obs, target, text in inputs:
            bat = pre({**{k:torch.stack([v.clone() for _ in NOISE]) for k,v in obs.items()}, "task":[text]*len(NOISE)})
            s = tok.decode(bat["observation.language.tokens"][0], skip_special_tokens=True).strip()
            need(s == (text if tag == "none" else f"{text}\nAdvantage: positive"), "wrong ordinary deployment prompt")
            mdl.reset()
            with torch.inference_mode():
                arr = post(mdl.predict_action_chunk(bat, noise=noise.clone())).detach().cpu().numpy()
            need(arr.shape == (2,50,16) and np.isfinite(arr).all(), "invalid saved chunks")
            label = key(arm, case, t)
            predictions[label] = arr
            reported.append(dict(label=label, arm=arm, split=case["split"], task=case["task"], seed=case["seed"], frame=t,
                                 token=s, actions_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
                                 windows={str(k): [measure(a,target,k) for a in arr] for k in WINDOWS}))
            print("CPU_NOMINAL", arm, case["task"], case["seed"], t, flush=True)
        del mdl, pre, post
    path = H/"cpu-actions.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **predictions)
    c.save_once(H/"results.json", dict(kind="real-train-only-cpu-outputs", registration_sha256=c.sha(REG),
                                     action_sha256=c.sha(path), recorded=reported, no_evaluation_outcomes=True))


def audit(r):
    p = H/"cpu-actions.npz"
    o = c.load(H/"results.json")
    need(o["registration_sha256"] == c.sha(REG) and o["action_sha256"] == c.sha(p) and o["no_evaluation_outcomes"],
         "unbound CPU output")
    got = {v["label"]:v for v in o["recorded"]}
    all_ids = set()
    group = defaultdict(list)
    with np.load(p, allow_pickle=False) as a:
        for case in r["cases"]:
            for frame, _, ref, text in source(case,False):
                for arm, (_, tag) in MODELS.items():
                    k = key(arm,case,frame); g = got[k]; pred = a[k]
                    all_ids.add(k)
                    need(g["token"] == (text if tag=="none" else text+"\nAdvantage: positive")
                         and g["actions_sha256"] == hashlib.sha256(pred.tobytes()).hexdigest(), "prediction/prompt drift")
                    need(pred.shape == (2,50,16) and g["frame"] == frame and g["arm"] == arm
                         and (g["task"],g["seed"],g["split"]) == (case["task"],case["seed"],case["split"]),
                         "prediction sources do not align")
                    for n in WINDOWS:
                        m = [measure(a,ref,n) for a in pred]
                        np.testing.assert_allclose(m,g["windows"][str(n)],rtol=0,atol=1e-12)
                        group[case["split"],case["task"],arm,str(n)].extend(m)
        need(all_ids == set(got) == set(a.files) and len(all_ids)==len(o["recorded"]), "missing matched predictions")
    per, macro = {}, {}
    for split in SPLITS:
        per[split] = {t:{a:{str(n):np.mean(group[split,t,a,str(n)],axis=0).tolist() for n in WINDOWS} for a in MODELS}
                      for t in TASKS if (split,t,"B0","25") in group}
        macro[split] = {a:{str(n):np.mean([t[a][str(n)] for t in per[split].values()],axis=0).tolist() for n in WINDOWS}
                        for a in MODELS}
    return dict(kind="nominal-stock-clock-actor-action-diagnostic", no_claim_of_rollout_improvement=True,
                matched_chunk_queries=2*len(all_ids), recorded_SUCCESS_TRAIN_episodes=len(r["cases"]),
                by_task=per, task_macro=macro, column_order=["arm_rmse_rad", "grip_mismatch_fraction"],
                results_sha256=c.sha(H/"results.json"), limits="Successful-in-history training trajectories are not an independent control benchmark; other action chunks may also succeed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("register","sample","audit"))
    mode = ap.parse_args().mode
    if mode == "register":
        c.save_once(REG,binding())
        print("NOMINAL_RETENTION_REGISTERED", c.sha(REG), flush=True)
    else:
        r = c.load(REG)
        need(r == binding(), "changed source data, policy, or input configuration")
        if mode == "sample":
            need(not (H/"results.json").exists() and not (H/"cpu-actions.npz").exists(), "do not repeat fixed diagnostic")
            run(r)
        else:
            c.save_once(H/"audit.json",audit(r))
            print("NOMINAL_RETENTION_AUDITED",c.sha(H/"audit.json"),flush=True)
