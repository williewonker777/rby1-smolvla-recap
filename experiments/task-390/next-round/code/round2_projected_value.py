"""Fresh round2 OOF critic; legal-support projection and latest-only calibration."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from round2_corpus import E,sha,binding,calibration_only,validate_physical,verify_dependencies,need,TASKS
from recap_value import normalized_returns,terminal_advantages,oof_macro_gate

def write(path,doc):
    with path.open('x') as f:json.dump(doc,f,indent=2)
def reuse_cache(old,new,source,dest):
    """Rebind only the calibration bit; all physical identity fields must match."""
    need(calibration_only(old,new),'Cache rebind changes more than calibration')
    with np.load(source) as z:
        need(str(z['binding'])==binding(old),'Prior cache binding changed')
        need(z['x'].shape==(new['preterminal_actions']+1,592) and np.isfinite(z['x']).all(),'Prior cache invalid')
        if old==new:os.link(source,dest)
        else:np.savez_compressed(dest,x=z['x'],binding=binding(new))
    with np.load(source) as a,np.load(dest) as b:np.testing.assert_array_equal(a['x'],b['x'])

def load_raw(out):
    frozen=E/'code/train-lib/iter_recap_value.py';source=frozen.read_text()
    source=source.replace('4025<=e[\'seed\']<=4029','4030<=e[\'seed\']<=4034').replace('range(4025,4030)','range(4030,4035)')
    source=source.replace("if report['viable']:\n        np.savez_compressed(output/'value-labels.npz'", "if True:  # Private diagnostics only; outer hard gate controls publication.\n        np.savez_compressed(output/'raw-diagnostics.npz'").replace("sha(output/'value-labels.npz')","sha(output/'raw-diagnostics.npz')")
    source=source.replace("        if e['task'] not in thresholds:continue", "        arrays['values_'+str(i)]=predictions[i]\n        if e['task'] not in thresholds:continue")
    source=source.replace("        if positive in (0,len(pool)):raise ValueError('Collapsed calibration classes')", "        calibration[task]['collapsed']=positive in (0,len(pool))")
    path=out/'raw_fit_adapter.py';path.write_text(source);spec=importlib.util.spec_from_file_location('round2_raw',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def verify_outputs(out,cache_root,es,report):
    import torch
    from torch import nn
    models={}
    for fold in (0,1):
        saved=torch.load(out/f'raw/value-fold-{fold}.pt',map_location='cpu',weights_only=False)
        model=nn.Sequential(nn.Linear(602,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201));model.load_state_dict(saved['model']);model.eval();models[fold]=(model,saved['mean'],saved['std'])
    adv={};error=0.
    with np.load(out/'raw/raw-diagnostics.npz') as rawz,np.load(out/'value-labels.npz') as labels:
        need(len(labels.files)==2*len(es),'Verification label key count')
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon']
            with np.load(cache_root/f'{i:04d}.npz') as z:
                need(str(z['binding'])==binding(e),'Verification cache binding');x=z['x']
            task=np.zeros((len(x),10),np.float32);task[:,int(e['task'][1:])-1]=1;x=torch.from_numpy(np.concatenate([x,task],axis=1));model,mean,std=models[report['family_folds'][e['family']]]
            with torch.no_grad():pred=(model((x-mean)/std).softmax(-1)*torch.linspace(-1,0,201)).sum(-1).numpy()
            error=max(error,float(np.abs(pred-rawz[f'values_{i}']).max()));np.testing.assert_array_equal(pred,rawz[f'values_{i}'])
            lower=-1+np.arange(n+1)/(2*h);v=np.clip(pred.astype(float),lower,0);np.testing.assert_array_equal(v,labels[f'values_{i}'])
            t=np.arange(n);end=np.minimum(t+50,n);boot=end<n;adv[i]=-(end-t)/(2*h)-v[:-1];adv[i][boot]+=v[end[boot]]
            if not e['success']:adv[i][~boot]-=.5
        for task,threshold in report['thresholds'].items():
            pool=np.concatenate([adv[e['episode_index']] for e in es if e['task']==task and e['calibration']]);np.testing.assert_allclose(max(1e-7,float(np.percentile(pool,60))),threshold,atol=1e-15)
        for e in es:
            i=e['episode_index'];flags=adv[i]>report['thresholds'][e['task']]
            if e.get('correction_verified'):flags[e['actor_start']:]=True
            np.testing.assert_array_equal(flags,labels[f'labels_{i}'])
            if e['source']=='autonomous' and not e['success']:need(not flags[-50:].any(),'Verification terminal positivity')
    write(out/'verification.json',dict(verified_episodes=len(es),max_checkpoint_prediction_error=error,exact_projected_predictions=True,exact_reconstructed_labels=True,selection_eligible=False,eligible_for_round2_training=True,value_report_sha256=sha(out/'value-report.json'),labels_sha256=sha(out/'value-labels.npz')))

def main():
    p=argparse.ArgumentParser()
    for name in ('corpus','cache','prior-cache','baseline-report','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--diagnostic-partial',action='store_true');a=p.parse_args()
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CUDA must be disabled')
    verify_dependencies()
    corpus=json.loads(a.corpus.read_text());es=corpus['episodes'];prior=json.loads(Path(corpus['prior_corpus']).read_text());old=prior['episodes'];baseline=json.loads(a.baseline_report.read_text())
    need(sha(Path(corpus['prior_corpus']))==corpus['prior_corpus_sha256']==baseline['manifest_sha256'],'Baseline/prior corpus mismatch')
    need(sha(a.baseline_report.parent/'value-labels.npz')==baseline['labels_sha256'],'Baseline labels changed')
    need(corpus['production_complete'] or a.diagnostic_partial,'Pilot-only corpus cannot run production fit')
    need(not a.output.exists() and not a.cache.exists(),'Never overwrite prior outputs/cache')
    need(len({e['episode_index'] for e in es})==len(es) and [e['episode_index'] for e in es]==list(range(len(es))),'Noncanonical corpus label IDs')
    for e in es:
        need(e['task'] in TASKS and e['family']==f"{e['task']}:{e['seed']}" and 0<=e['seed']<10000,'Training family')
        need(not e['calibration'] or (e['source']=='autonomous' and 4030<=e['seed']<=4034),'Nonlatest calibration')
    validate_physical(corpus)
    a.output.mkdir(parents=True);a.cache.mkdir(parents=True);raw=load_raw(a.output)
    prereg=dict(corpus_sha256=sha(a.corpus),code_sha256=sha(__file__),adapter_sha256=sha(a.output/'raw_fit_adapter.py'),baseline_report_sha256=sha(a.baseline_report),updates_per_fold=1600,seed=1000,diagnostic_partial=a.diagnostic_partial,
        gates='full50 latest4030..34; OOF>=2% versus train-fold constants; common798 macro/tailMAE/bias <=1.02*prior798 projected; T1>=max72.5%,baseline-10pp; all tasks actual latest positives>=10% and both classes; legal support; zero full-H failure terminal positives')
    write(a.output/'preregistration.json',prereg)
    for e,original in zip(es,old):reuse_cache(original,e,a.prior_cache/f"{e['episode_index']:04d}.npz",a.cache/f"{e['episode_index']:04d}.npz")
    raw.cache(corpus,a.cache)
    rawdir=a.output/'raw';rawdir.mkdir();report=raw.run(corpus,a.cache,rawdir,1600);write(rawdir/'raw-report.json',report)
    need(sha(a.corpus)==prereg['corpus_sha256'],'Corpus changed during fit')
    values={};advantages={};rows=[];constants={f['fold']:f['task_constants'] for f in report['folds']};bad_support=0;clipped=0
    for f in report['folds']:need(not set(f['train_families'])&set(f['test_families']),'OOF family leakage')
    with np.load(rawdir/'raw-diagnostics.npz') as z:
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];v=z[f'values_{i}'].astype(float);lower=-1+np.arange(n+1)/(2*h);projected=np.clip(v,lower,0);target=normalized_returns(n,h,e['success'])
            need(np.all(abs(projected-target)<=abs(v-target)+1e-15),'Projection worsens pointwise error');clipped+=int((projected!=v).sum());bad_support+=int(((projected<lower)|(projected>0)).sum());values[i]=projected;advantages[i]=terminal_advantages(projected,n,h,e['success'],50)
            rows.append(dict(task=e['task'],episode_id=str(i),targets=target,predictions=projected,training_fold_mean=constants[raw.fold_for(e['family'])][e['task']]))
    gate=oof_macro_gate(rows);thresholds={};calibration={};missing=[]
    for task in TASKS:
        selected=[e for e in es if e['task']==task and e['calibration']]
        if not selected:missing.append(task);continue
        pool=np.concatenate([advantages[e['episode_index']] for e in selected]);thresholds[task]=max(1e-7,float(np.percentile(pool,60)));positive=int((pool>thresholds[task]).sum())
        calibration[task]=dict(episodes=len(selected),seeds=sorted(e['seed'] for e in selected),frames=len(pool),positive=positive,negative=len(pool)-positive,epsilon=thresholds[task])
    arrays={};normal=[];failed=[];common=defaultdict(list);tail={k:defaultdict(list) for k in ('prior','current')}
    with np.load(a.baseline_report.parent/'value-labels.npz') as previous:
        for e,row in zip(es,rows):
            i=e['episode_index'];n=e['preterminal_actions'];arrays[f'values_{i}']=values[i]
            if i<len(old):
                common[e['task']].append(float(np.abs(row['predictions']-row['targets']).mean()))
                if e['source']=='autonomous' and not e['success']:
                    for name,v in [('prior',previous[f'values_{i}']),('current',values[i])]:
                        residual=v[n-50:n]-row['targets'][n-50:n];tail[name][e['task']].append((float(np.abs(residual).mean()),float(abs(residual.mean()))))
            if e['task'] not in thresholds:continue
            flags=advantages[i]>thresholds[e['task']]
            if e.get('correction_verified'):flags[e['actor_start']:]=True
            arrays[f'labels_{i}']=flags
            if e['task']=='T1' and e['source']=='oracle':normal.append(flags[47:59])
            if e['source']=='autonomous' and not e['success']:need(n==e['horizon'],'Failure stop mismatch');failed.append(flags[-50:])
    common_mae=float(np.mean([np.mean(v) for v in common.values()]));tailstats={name:dict(mae=float(np.mean([np.mean(v,0)[0] for v in groups.values()])),bias=float(np.mean([np.mean(v,0)[1] for v in groups.values()]))) for name,groups in tail.items()}
    base_t1=baseline['normal_grasp_positive_support']['T1'];t1=None if not normal else dict(frames=sum(len(v) for v in normal),positive=sum(int(v.sum()) for v in normal))
    full_calibration=len(calibration)==10 and all(c['seeds']==list(range(4030,4035)) for c in calibration.values())
    checks=dict(full_cohort=corpus['production_complete'] and full_calibration and not a.diagnostic_partial,common_macro_mae=common_mae<=1.02*baseline['model_mae'],common_failure_tail_mae=tailstats['current']['mae']<=1.02*tailstats['prior']['mae'],common_failure_tail_bias=tailstats['current']['bias']<=1.02*tailstats['prior']['bias'],t1_support=t1 is not None and t1['positive']/t1['frames']>=max(.725,base_t1['positive']/base_t1['frames']-.10),task_classes=len(calibration)==10 and all(.10<=c['positive']/c['frames']<1 for c in calibration.values()),legal_support=bad_support==0,failed_terminal=not any(v.any() for v in failed),oof_constant_gate=gate['passed'])
    receipt=dict(passed=all(checks.values()),checks=checks,selection_eligible=False,diagnostic_partial=a.diagnostic_partial,episodes=len(es),common798_macro_mae=common_mae,global_macro_mae=gate['model_mae'],tail=tailstats,t1_normal=t1,calibration=calibration,missing_calibration_tasks=missing,clipped_observations=clipped,illegal_support=bad_support,failed_terminal=dict(frames=sum(len(v) for v in failed),positive=sum(int(v.sum()) for v in failed),calibrated_tasks=sorted(thresholds)),manifest_sha256=sha(a.corpus))
    write(a.output/'fit-receipt.json',receipt)
    if receipt['passed']:
        need(len(arrays)==2*len(es),'Unfilled actor/value labels')
        np.savez_compressed(a.output/'value-labels.npz',**arrays)
        report.update(gate);report.update(viable=True,production_scope=True,eligible_for_round2_training=True,selection_eligible=False,manifest_sha256=sha(a.corpus),labels_sha256=sha(a.output/'value-labels.npz'),thresholds=thresholds,calibration=calibration,normal_grasp_positive_support={'T1':t1},projection_gates=checks,fit_receipt_sha256=sha(a.output/'fit-receipt.json'),adaptation='snapshot critic with fixed legal support projection; latest4030..34 calibration epsilon>=1e-7')
        report['indicator_support']={}
        for task in TASKS:
            report['indicator_support'][task]={}
            for source in ('oracle','autonomous','scripted_recovery'):
                selected=[e for e in es if e['task']==task and e['source']==source];flags=np.concatenate([arrays[f"labels_{e['episode_index']}"][e['actor_start']:] for e in selected]) if selected else np.zeros(0,bool)
                report['indicator_support'][task][source]=dict(episodes=len(selected),eligible_frames=len(flags),positive=int(flags.sum()),negative=int((~flags).sum()))
        report['source_mae']={source:dict(episodes=sum(e['source']==source for e in es),model=float(np.mean([np.abs(r['predictions']-r['targets']).mean() for e,r in zip(es,rows) if e['source']==source]))) for source in {e['source'] for e in es}}
        write(a.output/'value-report.json',report)
        try:
            verify_outputs(a.output,a.cache,es,report)
        except Exception:
            # Never leave actor-consumable files after failed independent proof.
            for name in ('value-labels.npz','value-report.json'):
                (a.output/name).rename(a.output/('rejected-'+name))
            raise
    print('ROUND2_VALUE',json.dumps(receipt),flush=True)
if __name__=='__main__':main()
