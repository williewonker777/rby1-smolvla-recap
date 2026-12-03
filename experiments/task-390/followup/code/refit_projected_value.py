"""Fresh frozen-architecture OOF fit, then fixed support projection. Never selectable."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from collections import defaultdict


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2)
def count(a):return dict(frames=len(a),positive=int(a.sum()),negative=int((~a).sum()))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--corpus',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA must be hidden')
    E=Path(__file__).resolve().parents[2];W=E.parents[1]/'workspaces/task-387-rby1-smolvla-recap';P=W/'lightwheel_rby1_transfer';out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(E/'code/train-lib'),str(P/'vla_lab/scripts')]
    import numpy as np
    import torch
    from recap_value import normalized_returns,terminal_advantages,oof_macro_gate
    torch.set_num_threads(2)
    for name,root in [('training-seal.sha256',E/'code'),('production-dependencies.sha256',P)]:
        for line in (E/'code'/name).read_text().splitlines():
            digest,path=line.split(maxsplit=1);assert sha(root/path)==digest,path
    original=E/'code/train-lib/iter_recap_value.py';source=original.read_text()
    # Training is byte-identical; only diagnostic-export filename/gating differs.
    source=source.replace("if report['viable']:\n        np.savez_compressed(output/'value-labels.npz'", "if True:  # Always retain raw OOF diagnostics; never actor-compatible labels.\n        np.savez_compressed(output/'raw-diagnostics.npz'")
    source=source.replace("sha(output/'value-labels.npz')", "sha(output/'raw-diagnostics.npz')")
    assert "np.savez_compressed(output/'raw-diagnostics.npz'" in source
    (out/'raw_value_fit.py').write_text(source)
    spec=importlib.util.spec_from_file_location('fresh_frozen_value',out/'raw_value_fit.py');raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)
    corpus=json.loads(args.corpus.read_text());es=corpus['episodes'];original_es=json.loads((E/'round-01/corpus.json').read_text())['episodes']
    assert es[:795]==original_es and len(es)==798
    assert [(e['task'],e['success'],e['actor_start'],e['correction_verified']) for e in es[-3:]]==[('T4',False,186,False),('T5',True,360,True),('T6',True,135,True)]
    baseline=json.loads((E/'round-01/value/value-report.json').read_text());manifest_sha=sha(args.corpus)
    prereg=dict(corpus_sha256=manifest_sha,code_sha256=sha(__file__),frozen_fit_sha256=sha(original),adapter_sha256=sha(out/'raw_value_fit.py'),episodes=len(es),seed=1000,updates_per_fold=1600,selection_eligible=False,
        rules='fresh snapshot592+task critic; unchanged family OOF and true targets; project to[-1+t/(2H),0];epsilon=max(1e-7,latest task60th percentile); verified-success suffix only',
        gates=dict(global_macro_mae='<=1.02*original795',failed_autonomous_tail50_mae_bias='each<=.98*original795',t1_oracle_t47_58='>=72.5%',calibration='all10 tasks both classes and>=10% actual positives',support='all legal',failed_fullH_terminal50='0 positives'),baseline_report_sha256=sha(E/'round-01/value/value-report.json'))
    write(out/'preregistration.json',prereg);(out/'preregistration.sha256').write_text(sha(out/'preregistration.json')+'  preregistration.json\n')
    print('PREREGISTERED',sha(out/'preregistration.json'),flush=True)
    cache=out/'features';cache.mkdir();cache_reuse=[]
    for e in es[:795]:
        src=E/'cache/features'/f"{e['episode_index']:04d}.npz"
        with np.load(src) as z:
            assert str(z['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
            assert z['x'].shape==(e['preterminal_actions']+1,592) and np.isfinite(z['x']).all()
        os.link(src,cache/src.name);cache_reuse.append(e['episode_index'])
    write(out/'cache-reuse.json',cache_reuse)
    raw.cache(corpus,cache)
    for e in es[-3:]:
        with np.load(cache/f"{e['episode_index']:04d}.npz") as z,np.load(e['terminal_path']) as terminal:
            assert str(z['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
            assert z['x'].shape==(e['preterminal_actions']+1,592) and np.isfinite(z['x']).all()
            np.testing.assert_array_equal(z['x'][-1],raw.feature(terminal,terminal['state']))
    started=time.time();rawdir=out/'raw';rawdir.mkdir();report=raw.run(corpus,cache,rawdir,1600);write(rawdir/'raw-report.json',report)
    assert sha(args.corpus)==manifest_sha
    values={};advantages={};rows=[];clipped=0;support_bad=0
    for fold in report['folds']:assert not set(fold['train_families'])&set(fold['test_families'])
    constants={f['fold']:f['task_constants'] for f in report['folds']}
    with np.load(rawdir/'raw-diagnostics.npz') as rawz:
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];v=rawz[f'values_{i}'].astype(float);lower=-1+np.arange(n+1)/(2*h);p=np.clip(v,lower,0);target=normalized_returns(n,h,e['success'])
            assert np.all(abs(p-target)<=abs(v-target)+1e-15);clipped+=int((p!=v).sum());support_bad+=int(((p<lower)|(p>0)).sum());values[i]=p;advantages[i]=terminal_advantages(p,n,h,e['success'],50)
            rows.append(dict(task=e['task'],episode_id=str(i),targets=target,predictions=p,training_fold_mean=constants[raw.fold_for(e['family'])][e['task']]))
    projected=oof_macro_gate(rows);thresholds={};calibration={}
    for task in sorted({e['task'] for e in es}):
        selected=[e for e in es if e['task']==task and e['calibration']];assert len(selected)==5 and {e['seed'] for e in selected}==set(range(4025,4030))
        pool=np.concatenate([advantages[e['episode_index']] for e in selected]);thresholds[task]=max(1e-7,float(np.percentile(pool,60)));calibration[task]=dict(count(pool>thresholds[task]),episodes=len(selected),seeds=sorted(e['seed'] for e in selected),epsilon=thresholds[task])
    arrays={};normal=[];failed=[];tail_stats={name:defaultdict(list) for name in ('baseline','projected')};source_errors=defaultdict(list)
    with np.load(E/'round-01/value/value-labels.npz') as old:
        for e,row in zip(es,rows):
            i=e['episode_index'];n=e['preterminal_actions'];f=advantages[i]>thresholds[e['task']]
            if e.get('correction_verified'):f[e['actor_start']:]=True
            arrays[f'labels_{i}']=f;arrays[f'values_{i}']=values[i];source_errors[e['source']].append(float(np.abs(row['predictions']-row['targets']).mean()))
            if e['task']=='T1' and e['source']=='oracle':normal.append(f[47:59])
            if e['source']=='autonomous' and not e['success']:
                assert n==e['horizon'];failed.append(f[-50:]);target=row['targets'][n-50:n]
                for name,v in [('baseline',old[f'values_{i}']),('projected',values[i])]:
                    delta=v[n-50:n]-target;tail_stats[name][e['task']].append((float(np.abs(delta).mean()),float(abs(delta.mean()))))
    tail={name:dict(mae=float(np.mean([np.mean(x,0)[0] for x in groups.values()])),bias=float(np.mean([np.mean(x,0)[1] for x in groups.values()]))) for name,groups in tail_stats.items()}
    t1=count(np.concatenate(normal));bad_tail=count(np.concatenate(failed))
    gates=dict(global_mae=projected['model_mae']<=1.02*baseline['model_mae'],tail_mae=tail['projected']['mae']<=.98*tail['baseline']['mae'],tail_bias=tail['projected']['bias']<=.98*tail['baseline']['bias'],t1_support=t1['positive']/t1['frames']>=.725,all_task_support=all(.10<=c['positive']/c['frames']<1 for c in calibration.values()),legal_support=support_bad==0,failed_terminal=bad_tail['positive']==0,oof_constant_gate=projected['passed'])
    receipt=dict(passed=all(gates.values()),gates=gates,selection_eligible=False,integration_only=True,episodes=len(es),fit_seconds=time.time()-started,clipped_observations=clipped,support_violations=support_bad,global_mae=dict(baseline=baseline['model_mae'],projected=projected['model_mae']),tail_errors=tail,t1_normal=t1,failed_autonomous_tail50=bad_tail,calibration=calibration,source_mae={k:float(np.mean(v)) for k,v in source_errors.items()},new_records=[dict(episode_index=e['episode_index'],task=e['task'],success=e['success'],actor_start=e['actor_start'],suffix_actions=e['preterminal_actions']-e['actor_start'],actor_eligible=e['correction_verified']) for e in es[-3:]],manifest_sha256=manifest_sha,preregistration_sha256=sha(out/'preregistration.json'))
    write(out/'fit-receipt.json',receipt)
    if receipt['passed']:
        np.savez_compressed(out/'value-labels.npz',**arrays)
        report.update(projected);report.update(viable=True,selection_eligible=False,integration_only=True,manifest_sha256=manifest_sha,labels_sha256=sha(out/'value-labels.npz'),thresholds=thresholds,calibration=calibration,normal_grasp_positive_support={'T1':t1},source_mae=receipt['source_mae'],adaptation='fresh frozen snapshot critic; exact legal support projection; nonnegative calibration floor',projection_gates=gates,fit_receipt_sha256=sha(out/'fit-receipt.json'))
        # Replace raw indicator summaries; retain physical label contract/family folds.
        report['indicator_support']={}
        for task in thresholds:
            report['indicator_support'][task]={}
            for source in ('oracle','autonomous','scripted_recovery'):
                selected=[e for e in es if e['task']==task and e['source']==source]
                flags=np.concatenate([arrays[f"labels_{e['episode_index']}"][e['actor_start']:] for e in selected]) if selected else np.zeros(0,bool)
                report['indicator_support'][task][source]=dict(count(flags),episodes=len(selected))
        write(out/'value-report.json',report)
    print('PROJECTED_REFIT_RESULT',json.dumps(receipt),flush=True)

if __name__=='__main__':main()
