"""Use the real successful child row at the true native entry; never splice training images."""

from itertools import product
from pathlib import Path
import hashlib
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from witness import E, T, CHUNK, load, require, sha, bind_entry

R5 = T / "actor-train-ready/deploy/pretrained_model"
WEIGHT_SHA = "3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf"
WITNESS_SHA = "8627cacd3338ee15a1faea8f4b9142e3629330779c805ea1d907205a8591d3f7"
VIEWS = tuple(f"observation.images.{v}" for v in ("front", "left", "right"))
KEYS = ("observation.state", *VIEWS)
FLOW_SEEDS = (3119, 7231)


def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()


def raw_identity(r0, e, t, state, future):
    require(state.shape == (16,) and future.shape == (CHUNK, 16)
            and np.isfinite(state).all() and np.isfinite(future).all()
            and int(r0["episode_index"]) == e["physical_episode_index"]
            and int(r0["frame_index"]) == t
            and r0["task"] == e["instruction"]
            and np.array_equal(r0["observation.state"].numpy(), state[None])
            and not any(bool(r0[k+"_is_pad"].any()) for k in KEYS)
            and np.array_equal(r0["action"].numpy(), future) and not bool(r0["action_is_pad"].any()),
            "wrong physical row, genuine chunk, or clock")
    require(all(r0[k].ndim == 3 and r0[k].shape[0] == 3 and np.isfinite(r0[k].numpy()).all() for k in VIEWS),
            "invalid actual cameras")
    return r0


def exact_entry():
    reg = HERE.parent / "proof.json"
    require(sha(reg) == WITNESS_SHA, "TRAIN witness changed")
    sealed, = load(reg)["physical_historical_native_entries"]
    corpus, labels = T/"corpus.json", T/"fixed-equal-value/value-labels.npz"
    known = load(reg)["inputs_sha256"]
    for f in (corpus,labels):
        require(known[str(f.relative_to(E))] == sha(f), "TRAIN data changed")
    all_rows = {e["episode_index"]: e for e in load(corpus)["episodes"]}
    parent, child = (all_rows[sealed[k]] for k in ("parent", "child"))
    with np.load(labels, allow_pickle=False) as data:
        actual = bind_entry(parent, child, data[f"labels_{child['episode_index']}"])
    require(sealed == actual, "not same exact physical native query")
    return t_source(parent), t_source(child), parent, child, sealed["take_over"]


def t_source(e):
    p = Path(e["dataset_root"]).parent
    require(p.is_relative_to(E) and (p/"execution.npz").is_file(), "not physically bound TRAIN")
    return p


def observations(policy_config):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset

    p,c,parent,child,t = exact_entry()
    require(policy_config.action_delta_indices == list(range(CHUNK)), "wrong stock chunk")
    rows, custody = [], {}
    for role, root, e in (("original_parent",p,parent),("successful_child",c,child)):
        cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="local/train-native-entry", root=root/"dataset",
                                                       video_backend="pyav"), policy=policy_config)
        dataset = make_dataset(cfg)
        row = dataset[e["row_start"]+t]
        with np.load(root/"execution.npz",allow_pickle=False) as f:
            rows.append(raw_identity(row,e,t,f["states"][t],f["actions"][t:t+CHUNK]))
        videos = sorted((root/"dataset/videos").rglob("*.mp4"))
        require(len(videos)==3,"missing archived video")
        custody[role] = dict(
            source_sha256={str(f.relative_to(E)):sha(f) for f in
                           (root/"manifest.json",root/"execution.npz",root/"dataset/data/chunk-000/file-000.parquet",*videos)},
            cameras={k:digest(row[k].numpy()) for k in VIEWS}, state=digest(row["observation.state"].numpy()),
            physical_action50=digest(row["action"].numpy()), input_single_source=True,
            active_pad=int(row["action_is_pad"].sum()), displayed_instruction=row["task"],
        )
    return rows, custody


def evaluate():
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer

    require(not (HERE/"proof.json").exists() and not (HERE/"actions.npz").exists(), "one archived test")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    require(sha(R5/"model.safetensors")==WEIGHT_SHA, "R5 drift")
    policy = SmolVLAPolicy.from_pretrained(str(R5)).to("cpu").eval().requires_grad_(False)
    rows, custody = observations(policy.config)
    original, repair = rows
    require(torch.equal(original["observation.state"],repair["observation.state"])
            and not torch.equal(original["action"],repair["action"]), "causal entry lost")
    pre,post = make_pre_post_processors(policy.config, pretrained_path=str(R5),
                                         preprocessor_overrides={"device_processor":{"device":"cpu"}})
    raw = {k:torch.stack([row[k].clone() for row in rows for _ in FLOW_SEEDS]) for k in KEYS}
    raw["task"] = [row["task"] for row in rows for _ in FLOW_SEEDS]
    batch = pre(raw)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",local_files_only=True)
    for i,ids in enumerate(batch["observation.language.tokens"]):
        require(tok.decode(ids,skip_special_tokens=True).strip() == raw["task"][i]+"\nAdvantage: positive",
                "wrong deployed token stream")
    noise = torch.stack([torch.randn((50,32),generator=torch.Generator().manual_seed(z))
                         for _ in rows for z in FLOW_SEEDS])
    require(torch.equal(noise[:2],noise[2:]) and next(policy.parameters()).device.type=="cpu", "unmatched noise/device")
    policy.reset()
    with torch.no_grad():
        p = post(policy.predict_action_chunk(batch,noise=noise)).numpy()
    require(p.shape==(4,CHUNK,16) and np.isfinite(p).all(), "bad frozen actual prediction")
    a = [row["action"].numpy().copy() for row in rows]
    with (HERE/"actions.npz").open("xb") as f:
        np.savez_compressed(f,predicted=p,original=a[0],teacher=a[1])
    return dict(
        kind="real-stock-recovery-native-entry-train-data-v1", actor_weights=WEIGHT_SHA,
        source_witness_sha256=WITNESS_SHA, code_sha256=sha(HERE/"entry_pair.py"),
        action_sha256=sha(HERE/"actions.npz"), input_custody=custody,
        observed_original_task="T3", seed=4027, true_entry_frame=100, packet="50 actions; all measured and unpadded",
        flow_seeds=list(FLOW_SEEDS), results=metric(p,*a), used_training_row="successful_child",
        counterfactual_camera_check_evaluated_but_not_training=True,
        cannot_identify_codec_vs_physical_residual=True,
        optimizer_updates=0, evaluation_outcome_reads=0, registered_or_production_enabled=False,
        generalization_or_recovery_success_claim=False,
    )


def metric(p,original,success):
    require(p.shape==(4,CHUNK,16) and original.shape==success.shape==(CHUNK,16), "unexpected action arrays")
    d = p[2:].astype("float64")-p[:2].astype("float64")
    res = {}
    for n in (10,25,50):
        error = lambda x,y: float(np.sqrt(np.mean((x[..., :n,:14].astype("float64")-y[..., :n,:14])**2)))
        res[str(n)] = dict(
            same_camera_parent_teacher_arm_rmse=error(p[:2],success), successful_child_teacher_arm_rmse=error(p[2:],success),
            same_camera_parent_failed_arm_rmse=error(p[:2],original), successful_child_failed_arm_rmse=error(p[2:],original),
            matched_camera_pair_arm_rmse=float(np.sqrt(np.mean(d[:,:n,:14]**2))),
            parent_camera_teacher_left_grip_misses=((p[:2,:n,15] > .5) != (success[None,:n,15] > .5)).sum(axis=-1).astype(int).tolist(),
            child_camera_teacher_left_grip_misses=((p[2:,:n,15] > .5) != (success[None,:n,15] > .5)).sum(axis=-1).astype(int).tolist(),
        )
    return res


def audit():
    out = load(HERE/"proof.json")
    require(out["action_sha256"] == sha(HERE/"actions.npz") and out["code_sha256"] == sha(HERE/"entry_pair.py")
            and not out["registered_or_production_enabled"] and out["optimizer_updates"] == 0, "receipt drift")
    for role in out["input_custody"].values():
        require(all(sha(E/f)==v for f,v in role["source_sha256"].items()), "TRAIN original changed")
    p,c,_,_,t = exact_entry()
    with np.load(HERE/"actions.npz",allow_pickle=False) as f:
        require(set(f.files)=={"predicted","original","teacher"}, "extra/unaccounted arrays")
        for root,key in ((p,"original"),(c,"teacher")):
            with np.load(root/"execution.npz",allow_pickle=False) as raw:
                require(np.array_equal(f[key],raw["actions"][t:t+50]), "counterfactual artifact spliced source actions")
        require(metric(f["predicted"],f["original"],f["teacher"])==out["results"], "wrong paired prediction metrics")
    print("VERIFIED_REAL_STOCK_CHILD_NATIVE_ENTRY",sha(HERE/"proof.json"),out["results"]["50"])


if __name__=="__main__":
    import json
    if sys.argv[1]=="run":
        doc = evaluate()
        with (HERE/"proof.json").open("x") as f:
            f.write(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+"\n")
    elif sys.argv[1]=="audit":
        audit()
    else:
        raise SystemExit(2)
