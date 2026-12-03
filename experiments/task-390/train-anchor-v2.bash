#!/usr/bin/env bash
set -euo pipefail
e="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; w="$(realpath -e "$e/../../workspaces/task-387-rby1-smolvla-recap")"; base="$w/runs/B0-oracle-25000/checkpoints/025000/pretrained_model"; hist="$w/datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
(cd "$e/code"; sha256sum -c --quiet phase2-source.sha256)
"$e/runstage.bash" anchor-norm-v2 train ./run_python.sh "$e/code/fit_fixed_anchor_norm_v2.py" --base "$base" --replay "$hist" --output "$e/anchor-fixed" --steps 750 --warmup 75 --lr 8e-6
jq -e '.kind=="iter-recap-positive-demo-anchor" and .steps==750 and .optimizer_consumed_counts.oracle==12000 and .model_sha256!=.initial_model_sha256' "$e/anchor-fixed/actor_run.json">/dev/null
"$w/learena/bin/python" - "$base" "$e/anchor-fixed/deploy/pretrained_model" "$e/anchor-fixed/norm-parity.json" <<'PY'
import sys,json,hashlib
from pathlib import Path
from safetensors.numpy import load_file
import numpy as np
base,deploy,out=map(Path,sys.argv[1:])
res={}
for post in (False,True):
    pattern='policy_postprocessor*unnormalizer*.safetensors' if post else 'policy_preprocessor*normalizer*.safetensors'
    (a,)=base.glob(pattern); (b,)=deploy.glob(pattern)
    x,y=load_file(a),load_file(b)
    assert x and set(x)==set(y) and all(np.array_equal(x[k],y[k]) for k in x), pattern
    res['post' if post else 'pre']={'base_file':a.name,'deploy_file':b.name,'equal_tensor_keys':sorted(x),'base_sha256':hashlib.file_digest(a.open('rb'),'sha256').hexdigest(),'deploy_sha256':hashlib.file_digest(b.open('rb'),'sha256').hexdigest()}
out.write_text(json.dumps(res,indent=2)+'\n')
PY
echo "ANCHOR_ACCEPTED $(date -Is)"
