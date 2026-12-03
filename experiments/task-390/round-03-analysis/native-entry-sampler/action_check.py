"""Actual CPU action check at one proven native TRAIN query; not closed-loop evidence."""
from itertools import product
import gc
import hashlib
import sys

import numpy as np

from witness import HERE, E, T, load, require, sha

sys.path.insert(0, str(E / "followup/code"))
import diagnose_actor_corrections as core


MODELS = {
    "R1": (core.MODELS["R1"][0], "6f89f295859bc3be80208590dad78fe8a7a1e24c12df273bd75b032aca81e5dc"),
    "R4": (E/"next-round/specialist-ready/deploy/pretrained_model", "80047244e29722068e9a865505450e9aeb52538795bb685bef80d1e9407cf842"),
    "R5": (T/"actor-train-ready/deploy/pretrained_model", "3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf"),
}
SEEDS = (3119, 7231)
WITNESS = HERE / "proof.json"
OUTPUT = HERE / "actions.npz"
RESULT = HERE / "actions-proof.json"


def paths():
    require(sha(WITNESS) ==
            "8627cacd3338ee15a1faea8f4b9142e3629330779c805ea1d907205a8591d3f7", "witness drift")
    row, = load(WITNESS)["physical_historical_native_entries"]
    es = load(T/"corpus.json")["episodes"]
    p, c = (core.Path(es[row[k]]["dataset_root"]).parent for k in ("parent", "child"))
    for root, kind in product((p, c), ("manifest", "execution")):
        role = "parent" if root == p else "child"
        require(sha(root/("manifest.json" if kind=="manifest" else "execution.npz")) ==
                row[f"{role}_{kind}_sha256"], "physical TRAIN source drift")
    return p, c, row["take_over"]


def stats(actions, parent, changed, n):
    out = core.metrics(actions, parent, changed, n)
    for name, y in (("failed_parent", parent), ("success", changed)):
        difference = actions[:n, :14].astype("float64") - y[:n, :14].astype("float64")
        require(abs(out[f"arm_RMSE_to_{name}_rad"] - float(np.linalg.norm(difference) / np.sqrt(n*14))) < 1e-12,
                "metric mismatch")
    return out


def run():
    import torch
    from collect_recap_rollouts import policy_identity
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer

    require(not (OUTPUT.exists() or RESULT.exists()), "one archived diagnostic | require fresh output")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    p, c, t = paths()
    original, repaired = [LeRobotDataset("local/train-recovery-clock", root=x/"dataset", video_backend="pyav")[t]
                          for x in (p,c)]
    task = load(p/"manifest.json")["instruction"]
    with np.load(p/"execution.npz", allow_pickle=False) as old, np.load(c/"execution.npz", allow_pickle=False) as new:
        parent, teacher = old["actions"][t:t+50].copy(), new["actions"][t:t+50].copy()
        for data, nv in ((original,old),(repaired,new)):
            require(int(data["episode_index"]) == 0 and int(data["frame_index"]) == t and data["task"] == task
                    and np.array_equal(data["observation.state"].numpy(), nv["states"][t]), "off-target joint state")
    cams, hashes = {}, {}
    for view in core.VIEWS:
        name = "observation.images."+view
        raw, rerender = (x[name] for x in (original, repaired))
        require(raw.shape == rerender.shape and raw.shape[0] == 3
                and torch.isfinite(raw).all() and torch.isfinite(rerender).all(), "invalid TRAIN cameras")
        a,b = raw.numpy().astype("float64"), rerender.numpy().astype("float64")
        hashes[view] = dict(parent_decoded_sha256=hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
                            repair_decoded_sha256=hashlib.sha256(rerender.numpy().tobytes()).hexdigest(),
                            decoded_pixel_rmse_unit=float(np.sqrt(np.mean((a-b)**2))),
                            decoded_pixel_max_8bit=float(np.max(np.abs(a-b))*255))
        cams[name] = raw
    obs = {"observation.state": original["observation.state"], **cams}
    noise = torch.stack([torch.randn((50,32), generator=torch.Generator().manual_seed(seed)) for seed in SEEDS])
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_files_only=True)
    predictions, rows, identities = {}, [], {}
    for tag, (path, weights) in MODELS.items():
        identity = policy_identity(path)
        require(identity["files_sha256"]["model.safetensors"] == weights, "frozen model drift")
        identities[tag] = identity
        if tag=="R1":
            require(identity["sha256"] == load(p/"manifest.json")["policy"]["sha256"], "not the producing R1")
        policy = SmolVLAPolicy.from_pretrained(str(path)).to("cpu").eval()
        require(not next(policy.parameters()).is_cuda and policy.config.max_action_dim==32
                and policy.config.n_action_steps==policy.config.chunk_size==50, "wrong deployed action geometry")
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path),
                                             preprocessor_overrides={"device_processor": {"device": "cpu"}})
        pre = core.view_processor(pre, "positive", "positive")
        batch = pre({**{k:torch.stack([v.clone() for _ in SEEDS]) for k,v in obs.items()}, "task":[task]*len(SEEDS)})
        expected = task+"\nAdvantage: positive"
        for tok in batch["observation.language.tokens"]:
            require(tokenizer.decode(tok,skip_special_tokens=True).strip()==expected, "wrong deployed instruction")
        policy.reset()
        with torch.inference_mode():
            a = post(policy.predict_action_chunk(batch,noise=noise.clone())).detach().numpy()
        require(a.shape == (len(SEEDS), 50, 16) and np.isfinite(a).all(), "invalid real CPU action")
        predictions[tag] = a
        for ix, seed in enumerate(SEEDS):
            rows.append(dict(policy=tag, noise_seed=seed, chunk_sha256=hashlib.sha256(a[ix].tobytes()).hexdigest(),
                             metrics={str(n):stats(a[ix],parent,teacher,n) for n in (10,25,50)}))
        print(f"CPU completed {tag} matched positive T3/4027 native frame {t}",flush=True)
        del policy, pre, post, batch
        gc.collect()
    with OUTPUT.open("xb") as f:
        np.savez_compressed(f, **predictions)
    core.save_once(RESULT, dict(
        kind="single-physical-train-native-query-open-loop-actions-v1", source_witness_sha256=sha(WITNESS),
        actions_sha256=sha(OUTPUT), native_t=t, task="T3", train_seed=4027,
        matched_fixed_flow_noise_seeds=list(SEEDS), identities=identities, camera_decode=hashes,
        generated_actions=rows, optimizer_updates=0, no_simulator_or_eval_read=True,
        exact_recorded_policy_noise_reproduction=False, behavior_or_generalization_claim=False,
    ))


def audit():
    p,c,t = paths()
    r = load(RESULT)
    require(r["source_witness_sha256"] == sha(WITNESS) and r["actions_sha256"] == sha(OUTPUT)
            and r["native_t"] == t and r["behavior_or_generalization_claim"] is False
            and r["optimizer_updates"] == 0, "receipt drift")
    keyed = {(x["policy"],x["noise_seed"]): x for x in r["generated_actions"]}
    require(len(keyed)==len(r["generated_actions"])==6, "wrong CPU predictions")
    with np.load(p/"execution.npz",allow_pickle=False) as old, np.load(c/"execution.npz",allow_pickle=False) as new:
        parent,corrected = old["actions"][t:t+50].copy(),new["actions"][t:t+50].copy()
    with np.load(OUTPUT, allow_pickle=False) as data:
        require(set(data.files)==set(MODELS), "unaccounted prediction arrays")
        for name in MODELS:
            for i,z in enumerate(SEEDS):
                a=data[name][i]
                row=keyed[name,z]
                require(row["chunk_sha256"] == hashlib.sha256(a.tobytes()).hexdigest() and
                        row["metrics"] == {str(n):stats(a,parent,corrected,n) for n in (10,25,50)},
                        "action tensor or metric drift")
            print(name, "25 teacher-arm RMSE mean", np.mean([
                keyed[name,z]["metrics"]["25"]["arm_RMSE_to_success_rad"] for z in SEEDS]))
    print("SINGLE_TRAIN_FAMILY_NOT_BEHAVIOR",sha(RESULT))


if __name__ == "__main__":
    (run if sys.argv[1]=="run" else audit)()
