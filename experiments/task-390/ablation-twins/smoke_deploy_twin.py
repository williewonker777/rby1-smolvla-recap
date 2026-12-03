"""Independent CPU deployment equivalence on a recorded, training-only observation."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from safetensors import safe_open
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from transformers import AutoTokenizer


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


# Ablation-twin copy of code/smoke_deploy.py: raw and ready must NOT carry the advantage text.
def run_one(model_path, observation, positive_expected):
    started = time.monotonic()
    policy = SmolVLAPolicy.from_pretrained(str(model_path)).to('cpu').eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(model_path),
                       preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    policy.reset()
    torch.manual_seed(1000)
    with torch.inference_mode():
        batch = pre(observation)
        normalized = policy.predict_action_chunk(batch)
        actions = post(normalized).detach().cpu().numpy()
    tokenizer = AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
                                              local_files_only=True)
    text = tokenizer.decode(batch['observation.language.tokens'][0],skip_special_tokens=True)
    if 'Advantage' in text:
        raise ValueError('ablation twin: advantage text present in tokenized input')
    if actions.shape != (1,50,16) or not np.isfinite(actions).all():
        raise ValueError(f'Invalid 50x16 chunk: {actions.shape}')
    result = {'model_path':str(model_path),'model_sha256':sha(model_path/'model.safetensors'),
              'tokenized_text':text,'shape':list(actions.shape),
              'action_min':float(actions.min()),'action_max':float(actions.max()),
              'action_sha256':hashlib.sha256(actions.tobytes()).hexdigest(),
              'seconds':time.monotonic()-started}
    state = batch['observation.state'].detach().cpu().numpy()
    del policy, pre, post, batch
    gc.collect()
    print('CPU_CHUNK_VERIFIED',model_path,result['seconds'],flush=True)
    return actions,state,result


def main():
    p=argparse.ArgumentParser()
    for k in ('raw','ready','base','episode','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--frame',type=int,default=50)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    manifest=json.loads((a.episode/'manifest.json').read_text())
    if manifest['split']!='train' or not 4000<=manifest['seed']<4050:
        raise ValueError('Training-only observation required')
    ds=LeRobotDataset('local/deploy-cpu-smoke',root=a.episode/'dataset',video_backend='pyav')
    row=ds[a.frame]
    obs={'task':[row['task']],'observation.state':row['observation.state'][None]}
    obs.update({k:row[k][None] for k in ('observation.images.front','observation.images.left','observation.images.right')})
    outputs=[run_one(path,obs,positive) for path,positive in ((a.raw,True),(a.ready,True),(a.base,False))]
    raw,ready,base=outputs
    delta=float(np.max(np.abs(raw[0]-ready[0])))
    if delta>1e-6: raise ValueError(f'Canonicalization changed actions: {delta}')
    if not np.array_equal(raw[1],ready[1]): raise ValueError('Preprocessor state drift')
    changed=float(np.max(np.abs(base[0]-ready[0])))
    if changed<=1e-7: raise ValueError('No action change from B0')
    tensor_diff=[]
    with safe_open(a.base/'model.safetensors',framework='pt') as b, safe_open(a.ready/'model.safetensors',framework='pt') as r:
        for k in b.keys():
            if 'action_out_proj' in k:
                before,after=b.get_tensor(k),r.get_tensor(k)
                tensor_diff.append({'tensor':k,'changed':int((before!=after).sum()),
                                    'max_abs':float((before-after).abs().max())})
    if not any(x['changed'] for x in tensor_diff): raise ValueError('No action head training')
    doc={'passed':True,'device':'cpu','seed':1000,'frame':a.frame,
         'observation_manifest_sha256':sha(a.episode/'manifest.json'),
         'raw_ready_max_action_difference':delta,'base_ready_max_action_difference':changed,
         'raw_ready_preprocessed_state_equal':True,'models':[x[2] for x in outputs],
         'action_head_differences':tensor_diff,
         'limitation':'single observation deterministic CPU inference, not success evaluation'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(doc,f,indent=2)
    print('CPU_DEPLOY_PASS',a.output,delta,changed,flush=True)


if __name__=='__main__':
    main()
