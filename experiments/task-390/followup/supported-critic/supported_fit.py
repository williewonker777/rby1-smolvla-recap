"""CPU-friendly spatial RGB critic; task/state only, no clock or simulator geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from horizon_features import horizon_features
from legal_support import target_bins,decode_mean,threshold
from recap_value import normalized_returns, terminal_advantages, oof_macro_gate


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fold_for(family):
    return int(hashlib.sha256(('1000:'+family).encode()).hexdigest()[:8],16)%2


def feature(images,state):
    parts=[]
    for key in ('front','left','right'):
        image=torch.as_tensor(np.array(images[key],copy=True))
        if image.shape[-1]==3: image=image.permute(2,0,1)
        image=image.float()
        if image.max()>1: image=image/255
        parts.append(torch.nn.functional.adaptive_avg_pool2d(image,(8,8)).flatten())
    parts.append(torch.as_tensor(state).float().flatten())
    x=torch.cat(parts)
    if x.shape!=(592,) or not torch.isfinite(x).all(): raise ValueError('Invalid visual/state features')
    return x.numpy()


def cache(corpus, output):
    """Decode each physical video once, dispatching frames by exact timestamp."""
    import av
    import pyarrow.parquet as pq
    from collections import defaultdict
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=True)
    if corpus.get('base_video_sha256'):
        root=Path(corpus['episodes'][0]['dataset_root'])
        from iter_recap_corpus import sha as stream_sha
        for path,want in corpus['base_video_sha256'].items():
            if stream_sha(root/path)!=want:raise ValueError('Base video changed')
    groups=defaultdict(list)
    for e in corpus['episodes']:
        groups[e['dataset_root']].append(e)
    for root, episodes in groups.items():
        root=Path(root)
        metas={r['episode_index']:r for f in (root/'meta/episodes').rglob('*.parquet')
               for r in pq.read_table(f).to_pylist()}
        numeric={}
        for f in (root/'data').rglob('*.parquet'):
            d=pq.read_table(f,columns=['index','episode_index','frame_index','observation.state']).to_pydict()
            for j,idx in enumerate(d['index']):
                numeric[idx]=(d['episode_index'][j],d['frame_index'][j],d['observation.state'][j])
        pending={}
        routes=defaultdict(list)
        for e in episodes:
            i=e['episode_index']; dest=output/f'{i:04d}.npz'
            if e.get('terminal_sha256') and sha(e['terminal_path'])!=e['terminal_sha256']:
                raise ValueError('Terminal observation changed')
            for path,want in e.get('video_sha256',{}).items():
                if sha(root/path)!=want:raise ValueError('Rollout video changed')
            binding=hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
            if dest.exists():
                with np.load(dest) as z:
                    if str(z['binding'])!=binding: raise ValueError('Stale cache')
                continue
            n=e['preterminal_actions']; physical=n+int(e['source']=='oracle')
            x=np.zeros((n+1,592),np.float32)
            for t in range(physical):
                ep,frame,state=numeric[e['row_start']+t]
                if ep!=e['physical_episode_index'] or frame!=t: raise ValueError('Numeric join')
                x[t,-16:]=state
            if e['source']!='oracle':
                with np.load(e['terminal_path']) as z:x[n]=feature(z,z['state'])
            pending[i]=(e,x,binding)
            meta=metas[e['physical_episode_index']]
            for cam_idx,cam in enumerate(('front','left','right')):
                key='videos/observation.images.'+cam
                path=root/'videos'/('observation.images.'+cam)/f"chunk-{meta[key+'/chunk_index']:03d}"/f"file-{meta[key+'/file_index']:03d}.mp4"
                begin=round(meta[key+'/from_timestamp']*15)
                routes[path].append((begin,begin+physical,i,cam_idx))
        counts=defaultdict(int)
        for path,spans in routes.items():
            print('DECODE_VIDEO',str(path),sum(b-a for a,b,_,_ in spans),flush=True)
            spans.sort(); cursor=0
            with av.open(str(path)) as container:
                container.streams.video[0].thread_count=2
                for frame in container.decode(video=0):
                    if frame.pts is None: raise ValueError('Missing video PTS')
                    at=float(frame.pts*frame.time_base)*15; idx=round(at)
                    if abs(at-idx)>.01: raise ValueError('Video not aligned to 15fps')
                    while cursor<len(spans) and idx>=spans[cursor][1]:cursor+=1
                    if cursor==len(spans):break
                    start,end,i,c=spans[cursor]
                    if idx<start:continue
                    rgb=frame.to_ndarray(format='rgb24')
                    tensor=torch.from_numpy(rgb).permute(2,0,1).float()/255
                    grid=torch.nn.functional.adaptive_avg_pool2d(tensor,(8,8)).flatten().numpy()
                    pending[i][1][idx-start,c*192:(c+1)*192]=grid
                    counts[i,c]+=1
        for i,(e,x,binding) in pending.items():
            expected=e['preterminal_actions']+int(e['source']=='oracle')
            if any(counts[i,c]!=expected for c in range(3)):raise ValueError('Video frame count mismatch')
            if not np.isfinite(x).all():raise ValueError('Nonfinite features')
            dest=output/f'{i:04d}.npz'
            np.savez_compressed(dest,x=x,binding=binding)
            print('FEATURES',i,len(x),flush=True)

def run(corpus, cache_root, output, updates=1600):
    torch.set_num_threads(2)
    es=corpus['episodes']; inputs={}; targets={}
    if updates<1 or len({e['episode_index'] for e in es})!=len(es):
        raise ValueError('Invalid updates or duplicate label index')
    if any(not 0<=e['seed']<10000 or e['family']!=f"{e['task']}:{e['seed']}" for e in es):
        raise ValueError('Invalid training family')
    if any(e.get('correction_verified',False) and (e['source']!='scripted_recovery' or not e['success']) for e in es):
        raise ValueError('Forced-positive provenance invalid')
    if any(e['calibration'] and (e['source']!='autonomous' or not 4025<=e['seed']<=4029) for e in es):
        raise ValueError('Calibration must use latest autonomous population')
    for e in es:
        i=e['episode_index']
        with np.load(cache_root/f'{i:04d}.npz') as z:
            binding=hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
            if str(z['binding'])!=binding:raise ValueError('Cache corpus mismatch')
            expected=(e['preterminal_actions']+1,592)
            if z['x'].shape!=expected or not np.isfinite(z['x']).all():
                raise ValueError('Incomplete feature array')
            inputs[i]=torch.from_numpy(z['x'])
        targets[i]=normalized_returns(e['preterminal_actions'],e['horizon'],e['success'])
    predictions={}; constants={}; histories=[]; fold_reports=[]
    for fold in (0,1):
        train=[e for e in es if fold_for(e['family'])!=fold]
        test=[e for e in es if fold_for(e['family'])==fold]
        if not train or not test or {e['task'] for e in train}!={e['task'] for e in es}:
            raise ValueError('Insufficient task/family support across OOF folds')
        # Spatial RGB and proprioception, plus the task identity.
        def x(e):
            return torch.cat((horizon_features(inputs[e['episode_index']],e['horizon']),torch.nn.functional.one_hot(torch.full((len(inputs[e['episode_index']]),),int(e['task'][1:])-1),10).float()),dim=1)
        tx=torch.cat([x(e)[::8] for e in train])
        ty=torch.cat([torch.as_tensor(target_bins(targets[e['episode_index']],e['horizon']))[::8] for e in train]).long()
        mean,std=tx.mean(0),tx.std(0).clamp_min(.01)
        torch.manual_seed(1000)
        model=nn.Sequential(nn.Linear(603,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201))
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        loss=None
        for step in range(updates):
            idx=torch.randint(len(tx),(128,))
            loss=nn.functional.cross_entropy(model((tx[idx]-mean)/std),ty[idx])
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            opt.zero_grad(); loss.backward(); opt.step()
        bins=torch.linspace(0,1,201)
        model.eval()
        with torch.no_grad():
            for e in test:
                i=e['episode_index']; predictions[i]=decode_mean((model((x(e)-mean)/std).softmax(-1)*bins).sum(-1).numpy(),e['horizon'])
                constants[i]=float(np.mean([targets[r['episode_index']].mean() for r in train if r['task']==e['task']]))
        torch.save(dict(model=model.state_dict(),mean=mean,std=std),output/f'value-fold-{fold}.pt')
        histories.append(float(loss))
        fold_reports.append(dict(fold=fold,train_episodes=len(train),test_episodes=len(test),
            train_families=sorted({e['family'] for e in train}),
            test_families=sorted({e['family'] for e in test}),
            task_constants={e['task']:constants[e['episode_index']] for e in test}))
    records=[dict(task=e['task'],episode_id=str(e['episode_index']),targets=targets[e['episode_index']],predictions=predictions[e['episode_index']],training_fold_mean=constants[e['episode_index']]) for e in es]
    report=oof_macro_gate(records, required_tasks=tuple(sorted({e["task"] for e in es})))
    report["production_scope"]=(len(es)>=765 and
        all({e['seed'] for e in es if e['task']==f'T{t}' and e['calibration']}==set(range(4025,4030)) for t in range(1,11)))
    adv={e['episode_index']:terminal_advantages(predictions[e['episode_index']],e['preterminal_actions'],e['horizon'],e['success'],50) for e in es}
    thresholds={}; calibration={}
    for task in {e['task'] for e in es}:
        selected=[e for e in es if e['task']==task and e['calibration']]
        if not selected:
            calibration[task]=dict(episodes=0,missing=True)
            continue
        pool=np.concatenate([adv[e['episode_index']] for e in selected])
        thresholds[task]=threshold(pool)
        positive=int((pool>thresholds[task]).sum())
        calibration[task]=dict(episodes=len(selected),seeds=sorted(e['seed'] for e in selected),
            frames=len(pool),positive=positive,negative=len(pool)-positive,
            ties=int((pool==thresholds[task]).sum()))
        calibration[task]['both_classes']=0<positive<len(pool)
        calibration[task]['minimum_positive_support']=positive/len(pool)>=.10
    arrays={}
    for e in es:
        i=e['episode_index']
        if e['task'] not in thresholds:continue
        flags=adv[i]>thresholds[e['task']]
        if e['source']=='scripted_recovery' and e.get('correction_verified',False):
            flags[e['actor_start']:]=True
        arrays['labels_'+str(i)]=flags
        arrays['values_'+str(i)]=predictions[i]
    report['label_contract']={}
    for e in es:
        i=e['episode_index']; n=e['preterminal_actions']
        if predictions[i].shape!=(n+1,) or not np.isfinite(predictions[i]).all():
            raise ValueError('Unfilled OOF predictions')
        if e['task'] in thresholds:
            if arrays['labels_'+str(i)].shape!=(n,):raise ValueError('Actor label join mismatch')
            report['label_contract'][str(i)]=dict(actor_rows=n,value_rows=n+1)
    report['indicator_support']={}
    for task in sorted(thresholds):
        report['indicator_support'][task]={}
        for source in ('oracle','autonomous','scripted_recovery'):
            selected=[e for e in es if e['task']==task and e['source']==source]
            flags=np.concatenate([arrays['labels_'+str(e['episode_index'])][e['actor_start']:] for e in selected]) if selected else np.zeros(0,bool)
            report['indicator_support'][task][source]=dict(episodes=len(selected),eligible_frames=len(flags),positive=int(flags.sum()),negative=int((~flags).sum()))
    report['source_mae']={}
    for source in sorted({e['source'] for e in es}):
        subset=[r for e,r in zip(es,records) if e['source']==source]
        report['source_mae'][source]=dict(episodes=len(subset),
            model=float(np.mean([np.abs(r['predictions']-r['targets']).mean() for r in subset])),
            constant=float(np.mean([np.abs(r['training_fold_mean']-r['targets']).mean() for r in subset])))
    report['normal_grasp_positive_support']={}
    for task in sorted(thresholds):
        sample=[e for e in es if e['task']==task and e['source']=='oracle']
        count=sum(min(12,max(0,e['preterminal_actions']-47)) for e in sample)
        positive=sum(int(arrays['labels_'+str(e['episode_index'])][47:59].sum()) for e in sample)
        report['normal_grasp_positive_support'][task]=dict(frames=count,positive=positive,
            diagnostic_only='fixed t47..58 prior audit window, not a source of labels')
    report.update(calibration=calibration,folds=fold_reports,boundary_policy='same-trajectory return; actor masks chunks crossing takeover and excludes shared prefix; force only verified-success suffix',viable=report['passed'] and report['production_scope'] and len(thresholds)==10,family_folds={e['family']:fold_for(e['family']) for e in es},thresholds=thresholds,updates_per_fold=updates,
                  loss=histories,adaptation='snapshot+official t/H;201 categorical bins on legal [L(t),0];epsilon>=1e-7; same-trajectory 50-step advantage; scripted suffix positive')
    if True:  # Diagnostic export, never overrides preregistered experiment gates.
        np.savez_compressed(output/'value-labels.npz',**arrays)
        report['labels_sha256']=sha(output/'value-labels.npz')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['cache','fit'])
    for key in ('corpus','cache','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(); corpus=json.loads(a.corpus.read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    if a.command=='cache': cache(corpus,a.cache)
    else:
        if any(a.output.glob('value-*')):raise ValueError('Value output already exists')
        report=run(corpus,a.cache,a.output)
        report['manifest_sha256']=sha(a.corpus)
        with (a.output/'value-report.json').open('x') as f:json.dump(report,f,indent=2)
        print('VALUE_GATE',report['viable'])

if __name__=='__main__': main()
