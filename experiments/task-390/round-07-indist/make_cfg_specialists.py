"""CFG deployments of the Round06-spec specialists for the Round07 in-distribution check (diagnostic only).

TASK-390 2026-11-30 (Claude, delegated diagnostic). pi*0.6 Sec. VI-B: "By default we evaluate with beta=1. In some
experiments we also consider inference with CFG" (Eq. 2, footnote 2 warns that large beta drives actions to
extremes). For each specialist T3/T7/T10 this writes cfg<beta>/<task>/deploy/pretrained_model: every file of
round-06-spec/actor-ready-<task>/deploy/pretrained_model symlinked, except policy_preprocessor.json, which is
recap_cfg.configure_cfg_json(<positive pipeline>, beta) exactly as round-04q-cfg/make_cfg_arm.py builds it.
Usage: make_cfg_specialists.py BETA [--check]
"""
import hashlib
import json
import sys
from pathlib import Path

C = Path(__file__).resolve().parent
E = C.parent
CFG_MODULE_SHA = "f5d4ac2c496638c624d3404cf9ed374b0a93a8cf75720b9b2b3adce2bfa602a6"
TASKS = ("T3", "T7", "T10")


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tag(beta):
    return f"{beta:g}".replace(".", "p")


def main(beta, check):
    import recap_cfg  # vla_lab/scripts
    if sha_file(recap_cfg.__file__) != CFG_MODULE_SHA:
        raise SystemExit("recap_cfg.py changed")
    if not 1 < beta <= 10:
        raise SystemExit("beta must be in (1, 10]")
    root = C / f"cfg{tag(beta)}"
    for task in TASKS:
        ready = E / f"round-06-spec/actor-ready-{task}/deploy/pretrained_model"
        deploy = root / task / "deploy/pretrained_model"
        files = sorted(f for f in ready.iterdir() if f.name != "policy_preprocessor.json")
        pre = json.dumps(recap_cfg.configure_cfg_json(json.loads((ready / "policy_preprocessor.json").read_text()), beta),
                         indent=2) + "\n"
        record = dict(kind="round07-cfg-specialist-v1", task=task, beta=beta, source=str(ready),
                      cfg_module_sha256=CFG_MODULE_SHA, linked={f.name: sha_file(f) for f in files},
                      preprocessor_sha256=hashlib.sha256(pre.encode()).hexdigest())
        if check:
            if (deploy / "policy_preprocessor.json").read_text() != pre:
                raise SystemExit(f"{task}: preprocessor differs from its regeneration")
            for f in files:
                if (deploy / f.name).resolve(strict=True) != f.resolve(strict=True):
                    raise SystemExit(f"{task}: {f.name} link target changed")
            if json.loads((root / task / "cfg-arm.json").read_text()) != record:
                raise SystemExit(f"{task}: cfg-arm.json differs")
            continue
        if deploy.exists():
            raise SystemExit(f"{deploy}: already written")
        deploy.mkdir(parents=True)
        for f in files:
            (deploy / f.name).symlink_to(f.resolve(strict=True))
        (deploy / "policy_preprocessor.json").write_text(pre)
        (root / task / "cfg-arm.json").write_text(json.dumps(record, indent=2) + "\n")
    print("CFG_SPECIALISTS_VERIFIED" if check else "CFG_SPECIALISTS_WRITTEN", root)


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2:] == ["--check"])
