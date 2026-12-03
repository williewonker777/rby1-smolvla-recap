"""CPU smoke of a CFG deployment, loaded the way vla_lab/scripts/eval_smolvla.py loads a policy.

TASK-390 2026-11-29 (Claude). On one recorded TRAIN observation (seed 4000-4049) it checks that
- the CFG directory's pipeline is the reference (positive) pipeline plus recap_cfg.UnconditionalTokensStep
  right after the tokenizer, and nothing else changed;
- the conditional tokens carry "Advantage: positive" and the unconditional tokens are the task alone;
- with the same flow noise, a beta = 1 copy of the CFG pipeline reproduces the reference chunk (|diff| <= 1e-5)
  and the CFG chunk differs from it (guidance is active);
- select_action returns one finite 16-dim action through the wrapped _get_action_chunk.
Writes OUTPUT with passed=true or raises. Not a success evaluation.
Usage: smoke_cfg.py --cfg DIR --reference DIR --episode EPISODE --work EMPTYDIR --output JSON [--frame 0]
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import recap_cfg  # noqa: E402  (vla_lab/scripts)

CAMERAS = ("observation.images.front", "observation.images.left", "observation.images.right")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_procs(policy, path):
    return make_pre_post_processors(policy.config, pretrained_path=str(path),
                                    preprocessor_overrides={"device_processor": {"device": "cpu"}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("cfg", "reference", "episode", "work", "output"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    need(not a.output.exists(), f"{a.output} exists")
    need(not a.work.exists() or not any(a.work.iterdir()), "work directory must be empty")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    manifest = json.loads((a.episode / "manifest.json").read_text())
    need(manifest["split"] == "train" and 4000 <= manifest["seed"] < 4050, "training-only observation required")

    cfg_doc = json.loads((a.cfg / "policy_preprocessor.json").read_text())
    ref_doc = json.loads((a.reference / "policy_preprocessor.json").read_text())
    steps = cfg_doc["steps"]
    k = [i for i, s in enumerate(steps) if s.get("class") == "recap_cfg.UnconditionalTokensStep"]
    need(len(k) == 1 and steps[k[0] - 1].get("registry_name") == "tokenizer_processor", "CFG step placement")
    beta = float(steps[k[0]]["config"]["beta"])
    need(steps[:k[0]] + steps[k[0] + 1:] == ref_doc["steps"], "CFG pipeline differs from the reference beyond the CFG step")
    for f in a.reference.iterdir():
        if f.name != "policy_preprocessor.json":
            need((a.cfg / f.name).resolve(strict=True) == f.resolve(strict=True) or sha(a.cfg / f.name) == sha(f),
                 f"{f.name}: CFG weights/files differ from the reference")
    one = json.loads(json.dumps(cfg_doc))
    one["steps"][k[0]]["config"]["beta"] = 1.0
    a.work.mkdir(parents=True, exist_ok=True)
    for f in a.cfg.iterdir():
        if f.name != "policy_preprocessor.json":
            (a.work / f.name).symlink_to(f.resolve(strict=True))
    (a.work / "policy_preprocessor.json").write_text(json.dumps(one, indent=2))

    policy = SmolVLAPolicy.from_pretrained(str(a.cfg)).to("cpu").eval()
    procs = {"cfg": load_procs(policy, a.cfg), "beta1": load_procs(policy, a.work), "reference": load_procs(policy, a.reference)}
    names = [type(s).__name__ for s in procs["cfg"][0].steps]
    need("UnconditionalTokensStep" in names, "CFG step not loaded")

    ds = LeRobotDataset("local/cfg-smoke", root=a.episode / "dataset", video_backend="pyav")
    row = ds[a.frame]
    obs = {"task": [row["task"]], "observation.state": row["observation.state"][None]}
    obs.update({c: row[c][None] for c in CAMERAS})

    def chunk(name):
        pre, post = procs[name]
        policy.reset()
        torch.manual_seed(1000)
        with torch.inference_mode():
            batch = pre(dict(obs))
            return batch, post(policy.predict_action_chunk(batch)).detach().cpu().numpy().astype(np.float64)

    batch, cfg = chunk("cfg")
    _, beta1 = chunk("beta1")
    _, ref = chunk("reference")
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", local_files_only=True)
    cond = tok.decode(batch["observation.language.tokens"][0], skip_special_tokens=True)
    uncond = tok.decode(batch[recap_cfg.UNCOND_TOKENS][0], skip_special_tokens=True)
    need("Advantage: positive" in cond, "conditional text lacks the positive indicator")
    need("Advantage" not in uncond and uncond.strip() and cond.startswith(uncond.rstrip("\n").rstrip()), "unconditional text is not the task alone")
    need(float(batch[recap_cfg.CFG_BETA].flatten()[0]) == beta, "beta not carried")
    need(cfg.shape == (1, 50, 16) and np.isfinite(cfg).all(), f"invalid CFG chunk {cfg.shape}")
    same = float(np.abs(beta1 - ref).max())
    moved = float(np.abs(cfg - ref).max())
    need(same <= 1e-5, f"beta=1 CFG differs from the reference by {same}")
    need(moved > 1e-7, "CFG chunk equals the reference: guidance inactive")
    pre, post = procs["cfg"]
    policy.reset()
    torch.manual_seed(1000)
    with torch.inference_mode():
        act = post(policy.select_action(pre(dict(obs)))).detach().cpu().numpy()
    need(act.shape == (1, 16) and np.isfinite(act).all(), f"invalid select_action output {act.shape}")
    need(float(np.abs(act[0] - cfg[0, 0]).max()) <= 1e-5, "select_action differs from the first CFG chunk action")
    doc = dict(passed=True, kind="round04q-cfg-smoke-v1", device="cpu", seed=1000, frame=a.frame, beta=beta,
               cfg=str(a.cfg), reference=str(a.reference), observation_manifest_sha256=sha(a.episode / "manifest.json"),
               cfg_preprocessor_sha256=sha(a.cfg / "policy_preprocessor.json"), steps=names,
               conditional_text=cond, unconditional_text=uncond,
               beta1_reference_max_abs=same, cfg_reference_max_abs=moved,
               cfg_reference_mean_abs=float(np.abs(cfg - ref).mean()), seconds=time.monotonic() - started,
               limitation="single observation deterministic CPU inference, not a success evaluation")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print("CFG_SMOKE_PASS", a.output, beta, same, moved, flush=True)


if __name__ == "__main__":
    main()
