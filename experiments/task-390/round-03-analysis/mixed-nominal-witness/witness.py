"""Read-only TRAIN producer binding and CPU-only feasibility, never a trainer."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
from collections import Counter
import numpy as np

H = Path(__file__).resolve().parent
E = H.parents[1]
T = E/'round-03-training'
W = (E/'../../workspaces/task-387-rby1-smolvla-recap').resolve()
P = W/'lightwheel_rby1_transfer'
sys.path[:0] = [str(T/'retention'), str(E/'next-round/code'), str(P/'vla_lab/scripts'), str(P/'scripts')]
import nominal_cache as nc
from flow_anchor import validate_views
from collect_recap_rollouts import policy_identity
need, sha, load = nc.need, nc.sha, nc.load
PATHS = {'B0':nc.B0, 'R3':E/'round-01/specialist-ready/deploy/pretrained_model',
         'R4':E/'next-round/specialist-ready/deploy/pretrained_model',
         'R5':T/'actor-train-ready/deploy/pretrained_model'}
IDS = {'B0':nc.B0_ID, 'R3':'a0f4e44b77334fdea30381b791d1f224b4429f5afd7b48b61b609ff650655968',
       'R4':'66d76fd1ef38b5e8384df5fa416d84a02d209d16f37944ddfc42a3b5560cef45'}

def save(name, data):
    with (H/name).open('x') as f:
        json.dump(data,f,indent=2,sort_keys=True);f.write('\n')

def validate_parent(e,p,producer):
    m=load(p/'manifest.json')
    need(e['source']=='autonomous' and e['success'] is True and m['success_original'] is True
         and m['split']=='train' and m['action_source']=='autonomous_policy'
         and m['task']==e['task'] and m['seed']==e['seed']
         and m['n_action_steps']==e['n_action_steps']==50
         and m['policy']['sha256']==e['policy_sha256']==IDS[producer]
         and sha(p/'manifest.json')==e['source_manifest_sha256'], 'not exact successful TRAIN producer')
    h=hashlib.sha256()
    with np.load(p/'execution.npz',allow_pickle=False) as z:
        for key in ('states','actions'):
            a=np.asarray(z[key],dtype='<f4')
            need(a.shape==(e['row_count'],16) and np.isfinite(a).all(),'bad physical controls')
            h.update(str(a.shape).encode());h.update(a.tobytes(order='C'))
    need(h.hexdigest()==e['numeric_sha256'],'raw numeric provenance mismatch')
    need(m['executed_actions']==e['preterminal_actions']==e['row_count'],'terminal padding')

def cycle_frames(cases,indices,rng):
    """Every family gets its first frame before second; exhaust bank before repeat."""
    while True:
        queues={i:rng.sample(cases[i]['frames'],len(cases[i]['frames'])) for i in indices}
        while any(queues.values()):
            active=[i for i in indices if queues[i]];rng.shuffle(active)
            for i in active:
                yield i,queues[i].pop()

def schedule(cases):
    rng=random.Random(18271); entries=[]
    streams={}
    for task in nc.TASKS:
        for lane in ('old','recent'):
            ix=[i for i,c in enumerate(cases) if c['task']==task and (c['producer']=='B0')==(lane=='old')]
            if not ix: ix=[i for i,c in enumerate(cases) if c['task']==task and c['producer']=='B0']
            streams[task,lane]=cycle_frames(cases,ix,rng)
    tasks=list(nc.TASKS)*150;rng.shuffle(tasks)
    for u,task in enumerate(tasks):
        for slot,lane in enumerate(('old','recent')):
            i,f=next(streams[task,lane]);c=cases[i];idx=len(entries)
            entries.append(dict(index=idx,update=u,slot=slot,requested_lane=lane,case_index=i,
                                task=task,seed=c['seed'],frame=f,producer=c['producer'],
                                fallback=lane=='recent' and c['producer']=='B0',flow_rng_seed=891000+idx))
    return entries

def validate_schedule(cases,entries):
    need(len(entries)==3000 and Counter(e['task'] for e in entries)=={t:300 for t in nc.TASKS},'balance')
    for u in range(1500):
        a,b=entries[2*u:2*u+2]
        need(a['update']==b['update']==u and a['slot']==0 and b['slot']==1 and a['task']==b['task']
             and a['producer']=='B0' and b['fallback']==(b['task']=='T7')
             and ((b['producer']=='B0')==b['fallback']),'bad paired producer/fallback')
    for e in entries:
        c=cases[e['case_index']]
        need(c['task']==e['task'] and c['seed']==e['seed'] and c['producer']==e['producer']
             and e['frame'] in c['frames'] and e['frame']%50==0
             and e['frame']+50<=c['original_preterminal_actions'],'off-grid/incomplete/mismatched frame')
    coverage={}
    for task in nc.TASKS:
        for lane in ('old','recent'):
            rows=[e for e in entries if e['task']==task and e['requested_lane']==lane]
            ix={i for i,c in enumerate(cases) if c['task']==task and (c['producer']=='B0')==(lane=='old')}
            if not ix: ix={i for i,c in enumerate(cases) if c['task']==task and c['producer']=='B0'}
            pool={(i,f) for i in ix for f in cases[i]['frames']}
            observed=[(r['case_index'],r['frame']) for r in rows]
            need(set(observed)<=pool and len(set(observed[:min(len(pool),len(rows))]))==min(len(pool),len(rows)), 'repeat before eligible bank exhausted')
            if lane=='recent' and task!='T7': need(set(observed)==pool,'recent coverage incomplete')
            need(len({r['case_index'] for r in rows[:len(ix)]})==len(ix),'family coverage-before-repeat')
            coverage[task+':'+lane]=dict(families=len(ix),eligible_frames=len(pool),unique_sampled=len(set(observed)),draws=len(rows))
    return coverage

def build():
    cp=T/'corpus.json'; corpus=load(cp)
    need(corpus['production_complete'] and len(corpus['episodes'])==947
         and sha(cp)=='d414d1808f56b30f3aa9f31a0fb00d01d238931096292956402cafe5d307ea49','not C947')
    cases=[]
    for e in corpus['episodes']:
        if e['source']!='autonomous' or e['success'] is not True:continue
        s=e['seed'];producer='B0' if 4000<=s<=4019 else 'R3' if 4030<=s<=4034 else 'R4' if 4035<=s<=4039 else None
        if producer is None:continue
        p=W/f"datasets/recap_rollouts/D1/train/{e['task']}/seed-{s}" if producer=='B0' else Path(e['dataset_root']).parent
        validate_parent(e,p,producer)
        frames=list(range(0,e['preterminal_actions']-49,50));need(frames,'no full chunk')
        videos=sorted((p/'dataset/videos').rglob('*.mp4'));need(len(videos)==3,'missing camera')
        files=[p/'manifest.json',p/'execution.npz',p/'terminal_observation.npz',p/'dataset/data/chunk-000/file-000.parquet',*videos]
        cases.append(dict(task=e['task'],seed=s,producer=producer,parent=str(p),frames=frames,instruction=e['instruction'],
                          original_preterminal_actions=e['preterminal_actions'],corpus_episode_index=e['episode_index'],
                          numeric_sha256=e['numeric_sha256'],input_sha256={str(f):sha(f) for f in files}))
    need(Counter(c['producer'] for c in cases)=={'B0':117,'R3':21,'R4':22},'case count')
    entries=schedule(cases);coverage=validate_schedule(cases,entries)
    bindings={k:policy_identity(p) for k,p in PATHS.items()}
    need(all(bindings[k]['sha256']==v for k,v in IDS.items()),'producer identity mismatch')
    need(bindings['R5']['files_sha256']['model.safetensors']=='3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf','R5 identity')
    result=dict(kind='mixed-producer-nominal-feasibility-only',train_only=True,optimizer_updates=0,training_authorized=False,
                corpus_sha256=sha(cp),cases=cases,entries=entries,bindings=bindings,coverage=coverage,
                counts=dict(Counter(e['producer'] for e in entries)),fallback=sum(e['fallback'] for e in entries),
                eligible_frames={k:sum(len(c['frames']) for c in cases if c['producer']==k) for k in IDS},
                source_sha256=sha(__file__),helper_sha256={str(f):sha(f) for f in (Path(nc.__file__),nc.FLOW_HELPER/'flow_anchor.py')})
    save('cases.json',result)
    print(json.dumps({k:result[k] for k in ('counts','fallback','eligible_frames')},sort_keys=True),flush=True)

def cpu():
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.configs.policies import PreTrainedConfig
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    s=load(H/'cases.json');validate_schedule(s['cases'],s['entries'])
    config=PreTrainedConfig.from_pretrained(str(PATHS['R5']),local_files_only=True)
    student_pre=make_pre_post_processors(config,pretrained_path=str(PATHS['R5']),preprocessor_overrides={'device_processor':{'device':'cpu'}})[0]
    records=[]
    for producer in IDS:
        need(policy_identity(PATHS[producer])==s['bindings'][producer],'changed policy')
        entry=next(e for e in s['entries'] if e['producer']==producer)
        raw=nc.raw_batch(s,[entry])
        mdl=SmolVLAPolicy.from_pretrained(str(PATHS[producer])).to('cpu').eval().requires_grad_(False)
        pre=make_pre_post_processors(mdl.config,pretrained_path=str(PATHS[producer]),preprocessor_overrides={'device_processor':{'device':'cpu'}})[0]
        teacher=nc.model_batch(pre,raw);student=nc.model_batch(student_pre,raw)
        nc.validate_prompt(teacher,[entry],s,producer!='B0');nc.validate_prompt(student,[entry],s,True)
        validate_views(student,teacher)
        before=torch.random.get_rng_state().clone();noise,time=nc.draw_flow(mdl,[entry],'cpu')
        need(torch.equal(before,torch.random.get_rng_state()),'RNG leak')
        with torch.no_grad(): velocity,loss,diag=nc.field(mdl,teacher,noise,time)
        err=float(((noise-mdl.prepare_action(teacher)-velocity).square()-diag['losses_after_forward']).abs().max())
        need(err<=1e-6 and not velocity.requires_grad and all(not p.requires_grad and p.device.type=='cpu' for p in mdl.parameters()),'field/frozen/device')
        records.append(dict(producer=producer,entry=entry,stock_loss_error=err,stock_loss=float(loss),
                            physical_digest=nc.physical_digest(teacher,0),r5_physical_digest=nc.physical_digest(student,0),
                            noise_sha256=nc.tensor_digest(noise),time_sha256=nc.tensor_digest(time),time=time.tolist(),
                            velocity_sha256=nc.tensor_digest(velocity),teacher_prompt=nc.tokenizer().decode(teacher['observation.language.tokens'][0],skip_special_tokens=True).strip(),
                            r5_prompt=nc.tokenizer().decode(student['observation.language.tokens'][0],skip_special_tokens=True).strip()))
        print('CPU_PRODUCER_WITNESS',producer,'loss_reconstruction',err,flush=True)
        del mdl,pre,teacher,student,velocity;gc.collect()
    save('witness.json',dict(cases_sha256=sha(H/'cases.json'),records=records,optimizer_updates=0,device='cpu',
                             r5_weights_loaded=False,r5_positive_processor_only=True,not_quality_or_improvement_evidence=True,
                             same_normalized_physical_inputs=True,global_flow_rng_restored=True))

if __name__=='__main__':
    {'bank':build,'cpu':cpu}[sys.argv[1]]()
