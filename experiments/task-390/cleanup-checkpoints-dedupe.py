"""TASK-390 disk cleanup (Claude, 2026-12-02 10:10; the user: "필요없는 부분 파일 정리하고 지우면서 해").

For every finished training run under this evidence folder (a checkpoints/last link and no running training): if
deploy/pretrained_model/model.safetensors is byte-identical (sha256) to checkpoints/last/pretrained_model/model.safetensors,
the whole checkpoints/ folder is deleted (its optimizer state is never resumed, its weights duplicate deploy/); otherwise only
checkpoints/<last>/training_state is deleted. deploy/, actor-ready/ (hardlinks to deploy), actor_run.json, logs, rollouts,
features and evaluation outputs stay. Nothing in a current script or symlink points into these folders (checked 10:05).
Usage: cleanup-checkpoints-dedupe.py [--dry-run] [--only RUN_DIR ...]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

E = Path(__file__).resolve().parent
LIST = E.parent / "disk-cleanup-20261202" / "task390-checkpoint-dedupe.txt"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def size(p):
    return int(subprocess.check_output(["du", "-sb", str(p)]).split()[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    runs = [Path(x).resolve() for x in a.only] if a.only else sorted(l.parent.parent for l in E.glob("**/checkpoints/last"))
    LIST.parent.mkdir(parents=True, exist_ok=True)
    freed = 0
    for d in runs:
        ck = d / "checkpoints"
        last = (ck / "last").resolve(strict=True)
        if not (d / "actor_run.json").exists() and not (d / "deploy").exists() and last.name != "020000":
            print("SKIP unfinished", d); continue
        dep = d / "deploy/pretrained_model/model.safetensors"
        model = last / "pretrained_model/model.safetensors"
        if dep.is_file() and model.is_file() and sha(dep) == sha(model):
            target, why = ck, "deploy holds identical weights"
        elif (last / "training_state").is_dir():
            target, why = last / "training_state", "optimizer state only (no identical deploy)"
        else:
            print("SKIP nothing", d); continue
        n = size(target)
        line = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), deleted=str(target), bytes=n, reason=why,
                    kept=[str(p) for p in (d / "deploy", d / "actor_run.json") if p.exists()])
        print(("DRY " if a.dry_run else "") + json.dumps(line))
        if not a.dry_run:
            shutil.rmtree(target)
            with LIST.open("a") as f:
                f.write(json.dumps(line) + "\n")
        freed += n
    print("FREED_GB", round(freed / 1e9, 1), "dry" if a.dry_run else "")


if __name__ == "__main__":
    main()
