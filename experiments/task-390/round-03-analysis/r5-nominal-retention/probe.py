"""Fixed CPU paired TRAIN-only nominal retention diagnostic; no rollout claims."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import importlib.util
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
H = Path(__file__).resolve().parent
E = H.parents[1]
OLD = E/'next-round/diagnostic/nominal-retention'
spec = importlib.util.spec_from_file_location('archived_nominal_probe', OLD/'probe.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
c = p.c
need = p.need
R5 = E/'round-03-training/actor-train-ready/deploy/pretrained_model'
R4 = E/'next-round/specialist-ready/deploy/pretrained_model'
NEW = 'latest_R4_success'

def provenance():
    old = c.load(OLD/'registration.json')
    need(c.sha(OLD/'audit.json') == 'fcc58a21959bc5fbaf87fefb967c320a96120cb69a299bbc7b7c11886c789edc', 'archive audit changed')
    need(c.sha(OLD/'probe.py') == old['source_sha256'] and c.sha(Path(c.__file__)) == old['helper_sha256'], 'archive source changed')
    need(p.audit(old) == c.load(OLD/'audit.json'), 'archive independent recomputation failed')
    need(old['noise_seeds'] == [3119,7231] and len(old['cases']) == 41, 'protocol changed')
    cohort_path = E/'round-03-acquisition/full-train-cohort.json'
    need(c.sha(cohort_path) == 'cb050a708de67e7c66aa2e426e6a45d510bc2406dd2e462ebb7574d550231526', 'cohort changed')
    cohort = c.load(cohort_path)
    need(cohort['rollouts_complete'] and not cohort['eligible_for_policy_evaluation'], 'not TRAIN cohort')
    cases = list(old['cases'])
    for e in cohort['episodes']:
        if not e['original_success']:
            continue
        root = Path(e['episode_dir']); m = c.load(root/'manifest.json')
        need(e['split'] == m['split'] == 'train' and m['train_eligible'] and m['success_original'] is True
             and m['action_source'] == 'autonomous_policy' and m['n_action_steps'] == 50
             and m['policy']['sha256'] == old['policies']['R4']['model']['sha256']
             and c.sha(root/'manifest.json') == e['manifest_sha256']
             and c.sha(root/'execution.npz') == e['execution_sha256'], 'invalid latest parent')
        length = m['executed_actions']; frames = [0,length//100*50]
        need(frames[1] >= 50 and frames[1]+50 <= length, 'invalid control grid')
        videos = sorted((root/'dataset/videos').rglob('*.mp4'))
        need(len(videos)==3, 'missing original views')
        files = [root/'manifest.json',root/'execution.npz',root/'dataset/data/chunk-000/file-000.parquet',*videos]
        cases.append(dict(task=e['task'],seed=e['seed'],split=NEW,parent=str(root),frames=frames,
                          input_sha256={str(f):c.sha(f) for f in files}))
    need(len(cases)==63, 'expected all 22 latest successes')
    for case in cases:
        for f,h in case['input_sha256'].items():
            need(c.sha(Path(f)) == h, 'TRAIN input changed: '+f)
    policies = {}
    for arm,path,sha in [('R4',R4,'80047244e29722068e9a865505450e9aeb52538795bb685bef80d1e9407cf842'),
                         ('R5',R5,'3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf')]:
        need(c.sha(path/'model.safetensors')==sha,'wrong frozen model')
        files = {f.name:c.sha(f) for f in path.iterdir() if f.is_file()}
        if arm=='R4':
            need(all(files[k]==v for k,v in old['policies']['R4']['model']['files_sha256'].items()),'R4 processor changed')
        policies[arm] = dict(path=str(path),files_sha256=files,conditioning='positive')
    return dict(cases=cases,policies=policies,noise_seeds=old['noise_seeds'],windows=[25,50],
                source_sha256=c.sha(Path(__file__)),archive_sha256={str(OLD/f):c.sha(OLD/f) for f in ['registration.json','audit.json','results.json','cpu-actions.npz','probe.py']},
                cohort_sha256=c.sha(cohort_path),actor_audit_sha256=c.sha(E/'round-03-training/actor-train-audit.json'),
                primary='Equal-task macro first25 arm RMSE vs genuine successful TRAIN commands; each group separate',
                no_evaluation_data=True,no_training=True,no_causal_ablation=True)

def sample(r):
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    noise=torch.stack([torch.randn((50,32),generator=torch.Generator().manual_seed(k)) for k in r['noise_seeds']])
    tok=AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct',local_files_only=True)
    output={}; records=[]
    for arm in ['R4','R5']:
        path=r['policies'][arm]['path']
        mdl=SmolVLAPolicy.from_pretrained(path).to('cpu').eval()
        need(not next(mdl.parameters()).is_cuda and mdl.config.n_action_steps==mdl.config.chunk_size==50 and mdl.config.max_action_dim==32,'geometry/device drift')
        pre,post=make_pre_post_processors(mdl.config,pretrained_path=path,preprocessor_overrides={'device_processor':{'device':'cpu'}})
        for case in r['cases']:
            if arm=='R4' and case['split']!=NEW: continue
            for frame,obs,target,text in p.source(case,True):
                bat=pre({**{k:torch.stack([v.clone() for _ in noise]) for k,v in obs.items()},'task':[text]*2})
                token=tok.decode(bat['observation.language.tokens'][0],skip_special_tokens=True).strip()
                need(token==text+'\nAdvantage: positive','wrong prompt')
                mdl.reset()
                with torch.inference_mode():
                    arr=post(mdl.predict_action_chunk(bat,noise=noise.clone())).detach().cpu().numpy()
                need(arr.shape==(2,50,16) and np.isfinite(arr).all(),'bad output')
                label=p.key(arm,case,frame); output[label]=arr
                records.append(dict(label=label,token=token,actions_sha256=p.hashlib.sha256(arr.tobytes()).hexdigest()))
                print('CPU_NOMINAL',arm,case['task'],case['seed'],frame,flush=True)
        del mdl,pre,post
    with (H/'cpu-actions.npz').open('xb') as f: np.savez_compressed(f,**output)
    c.save_once(H/'sampling.json',dict(cases_sha256=c.sha(H/'cases.json'),actions_sha256=c.sha(H/'cpu-actions.npz'),records=records,device='cpu',new_chunks=2*len(output)))

def audit(r):
    sampling=c.load(H/'sampling.json')
    need(sampling['cases_sha256']==c.sha(H/'cases.json') and sampling['actions_sha256']==c.sha(H/'cpu-actions.npz'),'unbound sampling')
    records={x['label']:x for x in sampling['records']}; groups=defaultdict(list); seen=set()
    with np.load(OLD/'cpu-actions.npz',allow_pickle=False) as old,np.load(H/'cpu-actions.npz',allow_pickle=False) as new:
        for case in r['cases']:
            for frame,_,target,text in p.source(case,False):
                arms=['R4','R5'] if case['split']==NEW else ['B0','R3','R4','R5']
                for arm in arms:
                    key=p.key(arm,case,frame)
                    fresh=arm=='R5' or case['split']==NEW
                    arr=(new if fresh else old)[key]
                    need(arr.shape==(2,50,16) and np.isfinite(arr).all(),'invalid chunks')
                    if fresh:
                        seen.add(key); rec=records[key]
                        need(rec['token']==text+'\nAdvantage: positive' and rec['actions_sha256']==p.hashlib.sha256(arr.tobytes()).hexdigest(),'hash/token mismatch')
                    for window in [25,50]:
                        groups[case['split'],case['task'],arm,str(window)].extend([p.measure(a,target,window) for a in arr])
        need(seen==set(new.files)==set(records) and len(seen)==170,'unpaired/missing new outputs')
    by_task={}; macro={}; changes={}
    for split in [*p.SPLITS,NEW]:
        tasks=sorted({x['task'] for x in r['cases'] if x['split']==split})
        arms=['R4','R5'] if split==NEW else ['B0','R3','R4','R5']
        by_task[split]={t:{a:{w:np.mean(groups[split,t,a,w],axis=0).tolist() for w in ['25','50']} for a in arms} for t in tasks}
        macro[split]={a:{w:np.mean([by_task[split][t][a][w] for t in tasks],axis=0).tolist() for w in ['25','50']} for a in arms}
        changes[split]={w:(np.array(macro[split]['R5'][w])-macro[split]['R4'][w]).tolist() for w in ['25','50']}
    original=c.load(OLD/'audit.json')['task_macro']
    for split in p.SPLITS:
        for arm in ['B0','R3','R4']:
            for w in ['25','50']: np.testing.assert_allclose(macro[split][arm][w],original[split][arm][w],atol=1e-14,rtol=0)
    return dict(task_macro=macro,by_task=by_task,R5_minus_R4=changes,columns=['arm_rmse_rad','grip_mismatch_fraction'],
                new_cpu_chunks=340,reused_cpu_chunks=492,parents=63,distinct_observations=126,
                no_behavioral_improvement_claim=True,causal_ablation=False,cases_sha256=c.sha(H/'cases.json'),sampling_sha256=c.sha(H/'sampling.json'))

if __name__=='__main__':
    import sys
    mode=sys.argv[1]
    r=provenance()
    if mode=='bind': c.save_once(H/'cases.json',r)
    else:
        need(r==c.load(H/'cases.json'),'provenance changed')
        if mode=='sample': sample(r)
        elif mode=='audit':
            result=audit(r); c.save_once(H/'audit.json',result); print(json.dumps(result['R5_minus_R4'],indent=2))
        else: raise ValueError(mode)
