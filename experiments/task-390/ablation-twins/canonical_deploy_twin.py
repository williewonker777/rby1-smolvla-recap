"""Ablation-twin copy of code/canonical_deploy.py: the raw deploy must carry NO advantage step. Source text: Create an immutable actor package; preserve actual trained weights and restore original normalizer bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
from safetensors.numpy import load_file


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):
    return json.loads(p.read_text())


def get_norm(root, operator):
    file=root/('policy_'+('post' if operator.startswith('un') else 'pre')+'processor.json')
    [step]=[s for s in load(file)['steps'] if s.get('registry_name')==operator+'_processor']
    return root/step['state_file'], step['config']


def main():
    p=argparse.ArgumentParser()
    for key in ('raw','base','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(); raw=a.raw/'deploy/pretrained_model'; tgt=a.output
    rec=load(a.raw/'actor_run.json')
    assert rec['model_sha256']==sha(raw/'model.safetensors') and rec['initial_model_sha256']==sha(a.base/'model.safetensors')
    assert rec['model_sha256']!=rec['initial_model_sha256'] and rec['optimizer_consumed_counts']['updates']==rec['steps']
    config=load(raw/'config.json'); assert config['chunk_size']==config['n_action_steps']==50 and config['type']=='smolvla'
    cond=[s for s in load(raw/'policy_preprocessor.json')['steps'] if 'advantage' in (str(s.get('class',''))+str(s.get('registry_name',''))).lower()]
    assert len(cond)==0, cond  # ablation twin: unconditional deploy
    if tgt.exists():
        doc=load(tgt/'norm-parity.json')
        assert sha(tgt/'deploy/pretrained_model/model.safetensors')==rec['model_sha256']
        for op in ('normalizer','unnormalizer'):
            base,_=get_norm(a.base,op); saved,_=get_norm(tgt/'deploy/pretrained_model',op)
            assert sha(base)==sha(saved)==doc[op]['accepted_sha256']
        return
    tmp=tgt.with_name(tgt.name+'.pending')
    tmp.mkdir(); dest=tmp/'deploy/pretrained_model'; dest.mkdir(parents=True); names={}
    audit={}
    for op in ('normalizer','unnormalizer'):
        b,bc=get_norm(a.base,op); r,rc=get_norm(raw,op)
        assert bc==rc, (op,'normalization configuration changed')
        x,y=load_file(b),load_file(r)
        assert x and set(x)==set(y)
        reshaped=[]
        for k in x:
            assert x[k].dtype==y[k].dtype and np.array_equal(x[k].reshape(-1),y[k].reshape(-1)), (k,'numerical normalization drift')
            if x[k].shape!=y[k].shape:
                assert {x[k].shape,y[k].shape}=={(1,),()} and k not in ('action.mean','action.std','observation.state.mean','observation.state.std'), (k,'active vector shape drift')
                reshaped.append(k)
        names[r.name]=b
        audit[op]=dict(raw_file=r.name,base_file=b.name,raw_sha256=sha(r),accepted_sha256=sha(b),keys=len(x),raw_length_one_scalar_reshapes=sorted(reshaped),all_numeric_values_exact=True)
    for f in sorted(raw.iterdir()):
        if not f.is_file(): raise ValueError(str(f))
        # Never change a linked source. Normalizer bytes are written into independent new files.
        if f.name in names: shutil.copyfile(names[f.name],dest/f.name)
        else: os.link(f,dest/f.name)
    for op in audit:
        b,_=get_norm(a.base,op); saved,_=get_norm(dest,op)
        assert sha(b)==sha(saved)==audit[op]['accepted_sha256']
    audit.update(base=str(a.base.resolve()),raw=str(raw.resolve()),model_sha256=sha(dest/'model.safetensors'),
                 raw_actor_run_sha256=sha(a.raw/'actor_run.json'))
    (tmp/'norm-parity.json').write_text(json.dumps(audit,indent=2)+'\n')
    rec['canonical_deploy_provenance']=dict(raw_actor_run=str((a.raw/'actor_run.json').resolve()),sha256=audit['raw_actor_run_sha256'],parity_sha256=sha(tmp/'norm-parity.json'))
    (tmp/'actor_run.json').write_text(json.dumps(rec,indent=2)+'\n')
    tmp.rename(tgt)
    print('CANONICAL_DEPLOY',tgt,rec['model_sha256'])


if __name__=='__main__':
    main()
