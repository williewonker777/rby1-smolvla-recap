"""CPU reload check for the plain-prompt specialist deploy (no 'Advantage' text at inference).

Checks: the deployed preprocessor tokenizes exactly B0's plain instruction; the
normalizer/unnormalizer tensors equal B0's; a finite 50x16 chunk that differs from
B0 on a TRAIN observation. Single observation only; not a success evaluation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
E = HERE.parent
sys.path.insert(0, str(E / "code"))
from smoke_deploy import run_one, sha  # noqa: E402
from canonical_deploy import get_norm  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('ready', 'base', 'episode', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    p.add_argument('--frame', type=int, default=0)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    manifest = json.loads((a.episode / 'manifest.json').read_text())
    if manifest['split'] != 'train' or not 4000 <= manifest['seed'] < 4050:
        raise ValueError('Training-only observation required')
    norms = {}
    for op in ('normalizer', 'unnormalizer'):
        b, bc = get_norm(a.base, op); r, rc = get_norm(a.ready, op)
        x, y = load_file(b), load_file(r)
        if bc != rc or set(x) != set(y) or not all(np.array_equal(x[k].reshape(-1), y[k].reshape(-1)) for k in x):
            raise ValueError(f'{op} state differs from B0')
        norms[op] = dict(base_sha256=sha(b), ready_sha256=sha(r), keys=len(x))
    ds = LeRobotDataset('local/deploy-cpu-smoke', root=a.episode / 'dataset', video_backend='pyav')
    row = ds[a.frame]
    obs = {'task': [row['task']], 'observation.state': row['observation.state'][None]}
    obs.update({k: row[k][None] for k in ('observation.images.front', 'observation.images.left', 'observation.images.right')})
    ready, base = (run_one(path, obs, False) for path in (a.ready, a.base))
    for name, out in (('ready', ready), ('base', base)):
        text = out[2]['tokenized_text'].strip()
        if 'Advantage' in text or text != row['task'].strip():
            raise ValueError(f'{name} prompt is not the plain instruction: {text!r}')
    changed = float(np.max(np.abs(base[0] - ready[0])))
    if changed <= 1e-7:
        raise ValueError('No action change from B0')
    doc = dict(passed=True, device='cpu', seed=1000, frame=a.frame, observation_manifest_sha256=sha(a.episode / 'manifest.json'),
               base_ready_max_action_difference=changed, normalization_equal_to_b0=norms,
               models=[ready[2], base[2]], limitation='single observation deterministic CPU inference, not success evaluation')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(doc, f, indent=2)
    print('PLAIN_DEPLOY_PASS', a.output, changed, flush=True)


if __name__ == '__main__':
    main()
