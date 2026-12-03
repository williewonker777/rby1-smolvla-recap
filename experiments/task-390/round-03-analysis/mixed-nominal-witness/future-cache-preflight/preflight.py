"""CPU-only, production-disabled sequential mixed-producer cache demonstration."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import gc
import json
from pathlib import Path
import sys
import numpy as np
import torch
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
import witness as w
nc=w.nc
need=nc.need
PRODUCTION_ENABLED=False


def source():
    s=nc.load(H.parent/'cases.json')
    need(nc.sha(H.parent/'witness.py')==s['source_sha256'],'changed witness implementation')
    need(nc.sha(w.T/'corpus.json')==s['corpus_sha256'],'changed corpus')
    nc.verify_files(s['helper_sha256'])
    w.validate_schedule(s['cases'],s['entries'])
    return s


def binding(s,entry):
    need(type(entry.get('index')) is int and 0<=entry['index']<len(s['entries'])
         and entry==s['entries'][entry['index']],'not sealed schedule entry')
    c=s['cases'][entry['case_index']];producer=c['producer']
    corpus=nc.load(w.T/'corpus.json')
    e=next(e for e in corpus['episodes'] if e['episode_index']==c['corpus_episode_index'])
    w.validate_parent(e,Path(c['parent']),producer)
    need(entry['frame'] in c['frames'] and entry['frame']%50==0
         and entry['frame']+50<=e['preterminal_actions'],'not full native query')
    need(entry['fallback']==(entry['requested_lane']=='recent' and entry['task']=='T7')
         and (not entry['fallback'] or producer=='B0'),'invalid fallback')
    nc.verify_files(c['input_sha256'])
    need(w.policy_identity(w.PATHS[producer])==s['bindings'][producer],'changed producer')
    return dict(entry=entry,producer=producer,policy=s['bindings'][producer],
                schedule_sha256=nc.digest(s),case_sha256=nc.digest(c),
                teacher_text=c['instruction']+('' if producer=='B0' else '\nAdvantage: positive'),
                student_text=c['instruction']+'\nAdvantage: positive')


def produce(directory,s,entry):
    """No externally supplied target: only the verified frozen stock teacher writes."""
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    directory=Path(directory)
    need(directory.resolve().is_relative_to(H.resolve()),'outside preflight sandbox')
    b=binding(s,entry)
    # Exclusive directory creation rejects doubles AND interrupted prior writes.
    path=directory/f"row-{entry['index']:04d}";path.mkdir(parents=True,exist_ok=False)
    mdl=SmolVLAPolicy.from_pretrained(b['policy']['path']).to('cpu').eval().requires_grad_(False)
    pre=make_pre_post_processors(mdl.config,pretrained_path=b['policy']['path'],preprocessor_overrides={'device_processor':{'device':'cpu'}})[0]
    batch=nc.model_batch(pre,nc.raw_batch(s,[entry]));nc.validate_prompt(batch,[entry],s,b['producer']!='B0')
    need(not batch['actions_id_pad'].any() and all(p.device.type=='cpu' and not p.requires_grad for p in mdl.parameters()),'not frozen unpadded CPU')
    noise,time=nc.draw_flow(mdl,[entry],'cpu')
    with torch.no_grad():velocity,_,diag=nc.field(mdl,batch,noise,time)
    error=float(((noise-mdl.prepare_action(batch)-velocity).square()-diag['losses_after_forward']).abs().max())
    need(error<=1e-6 and not velocity.requires_grad,'not actual stock target')
    arrays=path/'fields.npz'
    with arrays.open('xb') as f:np.savez(f,noise=noise.numpy(),time=time.numpy(),velocity=velocity.float().numpy())
    meta=dict(kind='mixed-producer-single-field-preflight-v1',binding=b,
              arrays_sha256=nc.sha(arrays),physical_sha256=nc.physical_digest(batch,0),
              noise_sha256=nc.tensor_digest(noise),time_sha256=nc.tensor_digest(time),
              stock_loss_error=error,teacher_frozen=True,production_enabled=False)
    with (path/'metadata.json').open('x') as f:json.dump(meta,f,sort_keys=True,indent=2)
    receipt=dict(index=entry['index'],arrays_sha256=nc.sha(arrays),metadata_sha256=nc.sha(path/'metadata.json'))
    del mdl,pre,batch,velocity;gc.collect()
    return receipt


def consume(directory,receipt,s,entry,student):
    """Caller must supply receipt from independently sealed index, never sidecar alone."""
    need(type(receipt) is dict and set(receipt)=={'index','arrays_sha256','metadata_sha256'}
         and type(receipt['index']) is int and receipt['index']==entry['index']
         and all(isinstance(receipt[k],str) and len(receipt[k])==64 and all(c in '0123456789abcdef' for c in receipt[k]) for k in ('arrays_sha256','metadata_sha256')),'malformed receipt')
    path=Path(directory)/f"row-{entry['index']:04d}"
    need(nc.sha(path/'fields.npz')==receipt['arrays_sha256'] and nc.sha(path/'metadata.json')==receipt['metadata_sha256'],'corrupt receipt/cache')
    m=nc.load(path/'metadata.json')
    need(m['kind']=='mixed-producer-single-field-preflight-v1' and m['binding']==binding(s,entry)
         and m['teacher_frozen'] is True and m['production_enabled'] is False
         and m['arrays_sha256']==receipt['arrays_sha256'],'cache binding mismatch')
    nc.validate_prompt(student,[entry],s,True)
    need(nc.physical_digest(student,0)==m['physical_sha256'],'physical view mismatch')
    with np.load(path/'fields.npz',allow_pickle=False) as z:
        need(set(z.files)=={'noise','time','velocity'} and all(z[k].dtype==np.float32 and np.isfinite(z[k]).all() for k in z.files),'invalid fields')
        fields={k:torch.from_numpy(z[k].copy()) for k in z.files}
    need(fields['noise'].shape==fields['velocity'].shape==(1,50,32) and fields['time'].shape==(1,)
         and (fields['time']>=.001).all() and (fields['time']<=1).all(),'invalid geometry/time')
    need(nc.tensor_digest(fields['noise'])==m['noise_sha256'] and nc.tensor_digest(fields['time'])==m['time_sha256'],'noise/time mismatch')
    return fields


def main():
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    need(not PRODUCTION_ENABLED,'production must stay disabled')
    s=source();entries=[next(e for e in s['entries'] if e['producer']==p) for p in w.IDS]
    receipts=[produce(H/'cache',s,e) for e in entries]
    with (H/'index.json').open('x') as f:json.dump(dict(cases_sha256=nc.sha(H.parent/'cases.json'),receipts=receipts),f,indent=2,sort_keys=True)
    need(w.policy_identity(w.PATHS['R5'])==s['bindings']['R5'],'changed student')
    mdl=SmolVLAPolicy.from_pretrained(str(w.PATHS['R5'])).to('cpu').eval().requires_grad_(False)
    pre=make_pre_post_processors(mdl.config,pretrained_path=str(w.PATHS['R5']),preprocessor_overrides={'device_processor':{'device':'cpu'}})[0]
    records=[]
    for e,r in zip(entries,receipts):
        batch=nc.model_batch(pre,nc.raw_batch(s,[e]));fields=consume(H/'cache',r,s,e,batch)
        with torch.no_grad(): v,_,diag=nc.field(mdl,batch,fields['noise'],fields['time'])
        err=float(((fields['noise']-mdl.prepare_action(batch)-v).square()-diag['losses_after_forward']).abs().max())
        need(err<=1e-6,'student stock reconstruction')
        with torch.no_grad():distance=nc.masked_distance(v,fields['velocity'],batch['actions_id_pad'],torch.ones(1,dtype=torch.bool))
        records.append(dict(entry=e,student_stock_loss_error=err,flow_distance=float(distance),same_cached_noise_time=True))
        print('PAIRED_CPU',e['producer'],'student_loss_error',err,flush=True)
    with (H/'witness.json').open('x') as f:json.dump(dict(records=records,index_sha256=nc.sha(H/'index.json'),source_sha256=nc.sha(__file__),optimizer_updates=0,production_enabled=False,quality_claim=False),f,indent=2,sort_keys=True)

if __name__=='__main__':main()
