"""CPU check of recap_cfg: beta=1 equals stock positive, beta=0 equals stock plain, select_action works."""
import json, os, shutil, sys, time
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import recap_processor, recap_cfg

E = Path("<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations")
raw = Path(sys.argv[1]); work = Path(sys.argv[2])
shutil.rmtree(work, ignore_errors=True)
stock = json.loads((raw / "policy_preprocessor.json").read_text())
docs = {"plain": stock, "pos": recap_processor.configure_pipeline_json(stock, mode="deploy")}
for b in (0.0, 1.0, 2.0):
    docs[f"cfg{b:g}"] = recap_cfg.configure_cfg_json(docs["pos"], b)
for name, doc in docs.items():
    d = work / name; d.mkdir(parents=True)
    for f in raw.iterdir():
        if f.name != "policy_preprocessor.json":
            (d / f.name).symlink_to(f.resolve())
    (d / "policy_preprocessor.json").write_text(json.dumps(doc, indent=2))
torch.set_num_threads(4)
policy = SmolVLAPolicy.from_pretrained(str(raw)).to("cpu").eval()
procs = {n: make_pre_post_processors(policy.config, pretrained_path=str(work / n),
                                     preprocessor_overrides={"device_processor": {"device": "cpu"}}) for n in docs}
print("steps cfg2:", [type(s).__name__ for s in procs["cfg2"][0].steps])
corpus = json.loads((E / "round-04-training/corpus.json").read_text())["episodes"]
e = next(x for x in corpus if x["source"] == "autonomous" and x["task"] == "T3")
ds = LeRobotDataset("local/probe", root=e["dataset_root"], video_backend="pyav")
row = ds[e["row_start"] + 60]
obs = {"observation.state": row["observation.state"][None]}
obs.update({k: row[k][None] for k in ("observation.images.front", "observation.images.left", "observation.images.right")})

def pred(name, seed=1000):
    pre, post = procs[name]
    o = dict(obs); o["task"] = [e["instruction"]]
    policy.reset(); torch.manual_seed(seed)
    with torch.inference_mode():
        return post(policy.predict_action_chunk(pre(o))).numpy()[0].astype(np.float64)
t0 = time.time()
out = {n: pred(n) for n in docs}
out["pos_seed2"] = pred("pos", 1001)
print("seconds", round(time.time() - t0, 1))
d = lambda a, b: float(np.abs(a - b).max())
print("max|cfg1-pos|", d(out["cfg1"], out["pos"]), " max|cfg0-plain|", d(out["cfg0"], out["plain"]))
print("max|pos-plain|", d(out["pos"], out["plain"]), " max|cfg2-pos|", d(out["cfg2"], out["pos"]), " max|pos-pos_seed2|", d(out["pos"], out["pos_seed2"]))
assert d(out["cfg1"], out["pos"]) < 1e-3 and d(out["cfg0"], out["plain"]) < 1e-3
pre, post = procs["cfg2"]; o = dict(obs); o["task"] = [e["instruction"]]; policy.reset(); torch.manual_seed(1000)
with torch.inference_mode():
    a = post(policy.select_action(pre(o)))
print("select_action", tuple(a.shape)); assert tuple(a.shape) == (1, 16)
# stock path untouched for batches without the CFG keys
pre, post = procs["pos"]; o = dict(obs); o["task"] = [e["instruction"]]; policy.reset(); torch.manual_seed(1000)
with torch.inference_mode():
    b = post(policy.select_action(pre(o)))
assert torch.allclose(b, torch.from_numpy(out["pos"][:1]).to(b.dtype), atol=1e-5)
print("TEST_CFG_PASS")
