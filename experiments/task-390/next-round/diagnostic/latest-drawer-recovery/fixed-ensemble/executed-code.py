"""Single fixed lawful projected OOF ensemble; independent diagnostic only."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import os
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,doc):
    with path.open('x') as f:json.dump(doc,f,indent=2)
def fold_for(family):return int(hashlib.sha256(('1000:'+family).encode()).hexdigest()[:8],16)%2

def production_gate(requested,corpus,primary_receipt,latest,checks,models_verified,audit_verified):
    full=(corpus.get('production_complete') is True and not corpus.get('diagnostic_only',False)
          and set(latest)=={f'T{i}' for i in range(1,11)} and all(c['seeds']==list(range(4030,4035)) and .10<=c['positive']/c['frames']<1 for c in latest.values()))
    return bool(requested and full and primary_receipt.get('passed') is False
                and primary_receipt.get('checks',{}).get('full_cohort') is True
                and models_verified and audit_verified and all(checks.values()))

def verify_published(a,es,reports,expected_hashes):
    """Independent second checkpoint pass and scalar label reconstruction."""
    import torch
    from torch import nn
    models={}
    for name,root in [('prior',a.prior),('primary',a.primary)]:
        for fold in (0,1):
            path=root/f'raw/value-fold-{fold}.pt';assert sha(path)==expected_hashes[str(path)]
            d=torch.load(path,map_location='cpu',weights_only=False);m=nn.Sequential(nn.Linear(602,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201));m.load_state_dict(d['model']);m.eval();models[name,fold]=(m,d['mean'],d['std'])
    report=json.loads((a.output/'value-report.json').read_text());advs={};max_error=0.
    with np.load(a.output/'value-labels.npz') as labels:
        assert len(labels.files)==2*len(es)
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];fold=fold_for(e['family'])
            with np.load(a.cache/f'{i:04d}.npz') as z:
                assert str(z['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest();x=z['x']
            task=torch.nn.functional.one_hot(torch.full((len(x),),int(e['task'][1:])-1),10).float();x=torch.cat([torch.from_numpy(x),task],1);lower=-1+np.arange(n+1)/(2*h);members=[]
            for name in ('prior','primary'):
                model,mean,std=models[name,fold]
                with torch.no_grad():raw=(model((x-mean)/std).softmax(-1)*torch.linspace(-1,0,201)).sum(-1).numpy().astype(float)
                members.append(np.maximum(lower,np.minimum(raw,0)))
            value=(members[0]+members[1])/2;max_error=max(max_error,float(np.abs(value-labels[f'values_{i}']).max()));np.testing.assert_array_equal(value,labels[f'values_{i}'])
            adv=np.empty(n)
            for t in range(n):adv[t]=(-50/(2*h)+value[t+50]-value[t]) if t+50<n else (-(n-t)-(0 if e['success'] else h))/(2*h)-value[t]
            advs[i]=adv
        for task,c in report['calibration'].items():
            pool=np.concatenate([advs[e['episode_index']] for e in es if e['task']==task and e['calibration']]);epsilon=max(1e-7,float(np.percentile(pool,60)));np.testing.assert_allclose(epsilon,c['epsilon'],atol=1e-15);assert int((pool>epsilon).sum())==c['positive']
        for e in es:
            i=e['episode_index'];flags=advs[i]>report['thresholds'][e['task']]
            if e.get('correction_verified'):flags[e['actor_start']:]=True
            np.testing.assert_array_equal(flags,labels[f'labels_{i}'])
            if e['source']=='autonomous' and not e['success']:assert not flags[-50:].any()
    assert report['labels_sha256']==sha(a.output/'value-labels.npz')
    assert report['fit_receipt_sha256']==sha(a.output/'fit-receipt.json')
    write(a.output/'verification.json',dict(verified_episodes=len(es),max_checkpoint_prediction_error=max_error,exact_projected_predictions=True,exact_reconstructed_labels=True,family_nonmembership_checks=2*len(es),selection_eligible=False,eligible_for_round2_training=True,value_report_sha256=sha(a.output/'value-report.json'),labels_sha256=sha(a.output/'value-labels.npz')))

def main():
    p=argparse.ArgumentParser()
    for name in ('prior','primary','corpus','cache','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--production',action='store_true');p.add_argument('--cohort',type=Path);p.add_argument('--repairs',type=Path)
    a=p.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'executed-code.py').write_bytes(Path(__file__).read_bytes())
    # Seal fixed rule before opening any corpus, arrays, reports, or checkpoints.
    prereg=dict(kind='fixed-half-projected-oof-ensemble-v1',production_requested=a.production,weights=[.5,.5],code_sha256=sha(__file__),inputs={k:str(getattr(a,k).resolve()) for k in ('prior','primary','corpus','cache')},
        purpose='one train-only variance-control readiness experiment; no optimizer/fitting or weight search',
        routing='sha256(1000:task:seed) first8hex modulo2; each network uses held-out fold for the entire family',
        transform='independently project each model to[-1+t/(2H),0], then exact arithmetic mean',
        gates='unchanged common798 macro and failed-tailMAE/bias <=1.02*prior projected; diagnostic T1 >=max72.5%,prior-10pp; full latest50 >=10% positives each task; full-population macroMAE at least2% better than primary train-fold constant; all support valid and failed-fullH-terminal positives0',
        partial_comparator='T1 uses ONLY the original prior798 calibration flags (R1 seeds4025..29) explicitly diagnostic; latest3 use their own task seeds4030 only; never mix populations or claim complete cohort',
        activation='actor-compatible output only on full audited latest50 after genuine primary full-fit failure and every original gate; selection_eligible=false pending root immutable train-only selection',
        stopping_rule='one fixed weight pair only; do not tune or retry')
    write(a.output/'preregistration.json',prereg);(a.output/'preregistration.sha256').write_text(sha(a.output/'preregistration.json')+'  preregistration.json\n');print('PREREGISTERED',sha(a.output/'preregistration.json'),flush=True)
    import torch
    from torch import nn
    torch.set_num_threads(2)
    corpus=json.loads(a.corpus.read_text());es=corpus['episodes'];old_report=json.loads((a.prior/'value-report.json').read_text());old_es=json.loads((a.prior.parent/'corpus.json').read_text())['episodes'];primary_report=json.loads((a.primary/'raw/raw-report.json').read_text());primary_receipt=json.loads((a.primary/'fit-receipt.json').read_text())
    for root in (a.prior,a.primary):
        training_contract=json.loads((root/'preregistration.json').read_text());assert training_contract['seed']==1000 and training_contract['updates_per_fold']==1600
    assert all(not e['calibration'] or (e['source']=='autonomous' and 4030<=e['seed']<=4034) for e in es)
    assert len(old_es)==798 and len(es)>=798 and primary_receipt['passed'] is False
    assert sha(a.corpus)==primary_receipt['manifest_sha256'] and sha(a.prior.parent/'corpus.json')==old_report['manifest_sha256']
    assert sha(a.prior/'value-labels.npz')==old_report['labels_sha256']
    for before,now in zip(old_es,es):
        b=dict(before);n=dict(now);b.pop('calibration');n.pop('calibration');assert b==n
    audit_verified=False
    if a.production and corpus.get('production_complete')is True:
        assert a.cohort is not None and a.repairs is not None
        assert sha(a.cohort)==corpus['cohort_sha256'] and sha(a.repairs)==corpus['children_sha256']
        from round2_corpus import validate_repair_index,validate_physical,verify_dependencies
        verify_dependencies();cohort=json.loads(a.cohort.read_text());repairs=json.loads(a.repairs.read_text())
        assert cohort['kind']=='sealed-next-recap-train-cohort-v1' and cohort['rollouts_complete']is True
        assert cohort['registration_sha256']==sha(a.cohort.parent/'full-registration.json')
        assert {(r['task'],r['seed']) for r in cohort['episodes']}=={(f'T{i}',seed) for i in range(1,11) for seed in range(4030,4035)}
        validate_repair_index(repairs,cohort['episodes'],sha(a.cohort),sha(a.repairs.parent/'repair-registration.json'));validate_physical(corpus);audit_verified=True
    reports={'prior':old_report,'primary':primary_report};models={};training_families={};model_hashes={}
    for name,root in [('prior',a.prior),('primary',a.primary)]:
        for fold in (0,1):
            details=next(f for f in reports[name]['folds'] if f['fold']==fold)
            train=set(details['train_families']);test=set(details['test_families']);assert train.isdisjoint(test)
            assert all(fold_for(f)!=fold for f in train) and all(fold_for(f)==fold for f in test)
            training_families[name,fold]=train
            path=root/f'raw/value-fold-{fold}.pt';model_hashes[str(path)]=sha(path)
            saved=torch.load(path,map_location='cpu',weights_only=False);m=nn.Sequential(nn.Linear(602,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201));m.load_state_dict(saved['model']);m.eval();models[name,fold]=(m,saved['mean'],saved['std'])
    predictions={};targets={};advantages={};shared_errors={name:defaultdict(list) for name in ('baseline','ensemble')};tail_errors={name:defaultdict(list) for name in shared_errors};all_errors=defaultdict(list);all_constant_errors=defaultdict(list);current_constants={f['fold']:f['task_constants'] for f in primary_report['folds']};max_primary_error=0.;max_prior_shared_error=0.;support_bad=0;membership_checks=0
    with np.load(a.primary/'raw/raw-diagnostics.npz') as primary_z,np.load(a.prior/'value-labels.npz') as prior_z:
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];family=e['family'];fold=fold_for(family)
            assert primary_report['family_folds'][family]==fold
            if i<798:assert old_report['family_folds'][family]==fold
            for name in ('prior','primary'):assert family not in training_families[name,fold];membership_checks+=1
            with np.load(a.cache/f'{i:04d}.npz') as z:
                assert str(z['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest();x=z['x'];assert x.shape==(n+1,592) and np.isfinite(x).all()
            task=np.zeros((n+1,10),np.float32);task[:,int(e['task'][1:])-1]=1;x=torch.from_numpy(np.concatenate([x,task],axis=1));lower=-1+np.arange(n+1)/(2*h);members=[]
            for name in ('prior','primary'):
                model,mean,std=models[name,fold]
                with torch.no_grad():v=(model((x-mean)/std).softmax(-1)*torch.linspace(-1,0,201)).sum(-1).numpy()
                if name=='primary':np.testing.assert_array_equal(v,primary_z[f'values_{i}']);max_primary_error=max(max_primary_error,float(abs(v-primary_z[f'values_{i}']).max()))
                q=np.clip(v.astype(float),lower,0)
                if name=='prior' and i<798:np.testing.assert_array_equal(q,prior_z[f'values_{i}']);max_prior_shared_error=max(max_prior_shared_error,float(abs(q-prior_z[f'values_{i}']).max()))
                members.append(q)
            value=.5*members[0]+.5*members[1];support_bad+=int(((value<lower)|(value>0)).sum());predictions[i]=value
            target=(-(n-np.arange(n+1))-(0 if e['success'] else h))/(2*h);targets[i]=target
            all_errors[e['task']].append(float(np.abs(value-target).mean()));all_constant_errors[e['task']].append(float(np.abs(current_constants[fold][e['task']]-target).mean()))
            t=np.arange(n);end=np.minimum(t+50,n);boot=end<n;adv=target[:-1]-value[:-1];adv[boot]=-50/(2*h)+value[end[boot]]-value[t[boot]]
            advantages[i]=adv
            if i<798:
                for name,v in [('baseline',prior_z[f'values_{i}']),('ensemble',value)]:
                    shared_errors[name][e['task']].append(float(np.abs(v-target).mean()))
                    if e['source']=='autonomous' and not e['success']:
                        assert n==h;delta=v[n-50:n]-target[n-50:n];tail_errors[name][e['task']].append((float(abs(delta).mean()),float(abs(delta.mean()))))
    def calibrate(selected):
        result={}
        for task in sorted({e['task'] for e in selected}):
            eps=[e for e in selected if e['task']==task];pool=np.concatenate([advantages[e['episode_index']] for e in eps]);threshold=max(1e-7,float(np.percentile(pool,60)));pos=int((pool>threshold).sum());result[task]=dict(episodes=len(eps),epsilon=threshold,frames=len(pool),positive=pos,negative=len(pool)-pos,seeds=sorted(e['seed'] for e in eps))
        return result
    latest=calibrate([e for e in es if e['calibration']]);old_cal=calibrate([e for e in old_es if e['calibration']]);assert old_cal['T1']['seeds']==list(range(4025,4030))
    normal=np.concatenate([advantages[e['episode_index']][47:59]>old_cal['T1']['epsilon'] for e in old_es if e['task']=='T1' and e['source']=='oracle'])
    tail_count=0;tail_positive=0
    for e in es:
        if e['source']=='autonomous' and not e['success']:
            assert e['preterminal_actions']==e['horizon'];adv=advantages[e['episode_index']][-50:];assert np.all(adv<=1e-15)
            threshold=latest.get(e['task'],old_cal[e['task']])['epsilon'];tail_count+=len(adv);tail_positive+=int((adv>threshold).sum())
    shared={name:float(np.mean([np.mean(v) for v in group.values()])) for name,group in shared_errors.items()};tails={name:dict(mae=float(np.mean([np.mean(v,0)[0] for v in group.values()])),bias=float(np.mean([np.mean(v,0)[1] for v in group.values()]))) for name,group in tail_errors.items()}
    base_t1=old_report['normal_grasp_positive_support']['T1'];common=dict(common_macro_mae=shared['ensemble']<=1.02*shared['baseline'],common_tail_mae=tails['ensemble']['mae']<=1.02*tails['baseline']['mae'],common_tail_bias=tails['ensemble']['bias']<=1.02*tails['baseline']['bias'],diagnostic_t1_old_calibration=bool(normal.mean()>=max(.725,base_t1['positive']/base_t1['frames']-.10)),legal_support=support_bad==0,failed_terminal_positive_zero=tail_positive==0)
    full_macro=float(np.mean([np.mean(v) for v in all_errors.values()]));constant_macro=float(np.mean([np.mean(v) for v in all_constant_errors.values()]));constant_gate=full_macro<=.98*constant_macro
    cohort_complete=corpus.get('production_complete')is True and not corpus.get('diagnostic_only',False) and set(latest)=={f'T{i}' for i in range(1,11)} and all(c['seeds']==list(range(4030,4035)) for c in latest.values())
    full=corpus.get('production_complete')is True and primary_receipt['checks'].get('full_cohort')is True and len(latest)==10 and all(c['seeds']==list(range(4030,4035)) and .10<=c['positive']/c['frames']<1 for c in latest.values())
    # Even future full input is readiness only: separate preregistered orchestrator decides integration.
    latest_t1=None
    if 'T1' in latest:
        f=np.concatenate([advantages[e['episode_index']][47:59]>latest['T1']['epsilon'] for e in es if e['task']=='T1' and e['source']=='oracle']);latest_t1=dict(frames=len(f),positive=int(f.sum()))
    production_checks={k:v for k,v in common.items() if k!='diagnostic_t1_old_calibration'}
    production_checks['latest_t1_support']=latest_t1 is not None and latest_t1['positive']/latest_t1['frames']>=max(.725,base_t1['positive']/base_t1['frames']-.10)
    production_checks['oof_constant_gate']=constant_gate
    readiness=full and all(production_checks.values())
    publish=production_gate(a.production,corpus,primary_receipt,latest,production_checks,membership_checks==2*len(es),audit_verified)
    result=dict(full_population_macro_mae=full_macro,full_population_training_fold_constant_mae=constant_macro,oof_constant_gate=constant_gate,diagnostic_checks=common,diagnostic_checks_passed=all(common.values()),full_cohort_readiness=readiness,selection_eligible=False,actor_labels_exported=publish,production_checks=production_checks,production_audit_verified=audit_verified,weights=[.5,.5],episodes=len(es),shared798_macro_mae=shared,shared_failure_tail=tails,diagnostic_t1_prior_calibrators=dict(frames=len(normal),positive=int(normal.sum()),epsilon=old_cal['T1']['epsilon'],source='R1 original4025..29 only; not latest-policy acceptance'),latest_calibration=latest,latest_t1=latest_t1,failed_terminal=dict(frames=tail_count,positive=tail_positive),support_violations=support_bad,family_nonmembership_checks=membership_checks,max_primary_reconstruction_error=max_primary_error,max_prior_shared_reconstruction_error=max_prior_shared_error,checkpoint_sha256=model_hashes,corpus_sha256=sha(a.corpus),preregistration_sha256=sha(a.output/'preregistration.json'))
    write(a.output/'comparison.json',result)
    receipt_checks=dict(production_checks,full_cohort=cohort_complete,latest_task_classes=len(latest)==10 and all(.10<=c['positive']/c['frames']<1 for c in latest.values()),primary_full_fit_failed=primary_receipt.get('passed')is False and primary_receipt.get('checks',{}).get('full_cohort')is True,audited_sources=audit_verified,models_verified=membership_checks==2*len(es))
    receipt=dict(passed=publish,checks=receipt_checks,prior_corpus_sha256=old_report['manifest_sha256'],latest_cohort_sha256=corpus.get('cohort_sha256'),repair_index_sha256=corpus.get('children_sha256'),manifest_sha256=sha(a.corpus),selection_eligible=False,eligible_for_round2_training=publish,weights=[.5,.5],comparison_sha256=sha(a.output/'comparison.json'),preregistration_sha256=sha(a.output/'preregistration.json'),checkpoint_sha256=model_hashes)
    write(a.output/'fit-receipt.json',receipt)
    if publish:
        arrays={};source_errors=defaultdict(list);per_task_errors=defaultdict(list);indicators={};normal_support={}
        for e in es:
            i=e['episode_index'];flags=advantages[i]>latest[e['task']]['epsilon']
            if e.get('correction_verified'):flags[e['actor_start']:]=True
            arrays[f'labels_{i}']=flags;arrays[f'values_{i}']=predictions[i]
            err=float(np.abs(predictions[i]-targets[i]).mean());source_errors[e['source']].append(err);per_task_errors[e['task']].append(err)
        for task in latest:
            indicators[task]={}
            for source in ('oracle','autonomous','scripted_recovery'):
                selected=[e for e in es if e['task']==task and e['source']==source];flags=np.concatenate([arrays[f"labels_{e['episode_index']}"][e['actor_start']:] for e in selected]) if selected else np.zeros(0,bool)
                indicators[task][source]=dict(episodes=len(selected),eligible_frames=len(flags),positive=int(flags.sum()),negative=int((~flags).sum()))
            flags=np.concatenate([arrays[f"labels_{e['episode_index']}"][47:59] for e in es if e['task']==task and e['source']=='oracle']);normal_support[task]=dict(frames=len(flags),positive=int(flags.sum()))
        np.savez_compressed(a.output/'value-labels.npz',**arrays)
        report=dict(primary_report,viable=True,passed=True,production_scope=True,eligible_for_round2_training=True,selection_eligible=False,model_mae=full_macro,constant_mae=constant_macro,manifest_sha256=sha(a.corpus),labels_sha256=sha(a.output/'value-labels.npz'),thresholds={t:c['epsilon'] for t,c in latest.items()},calibration=latest,normal_grasp_positive_support=normal_support,indicator_support=indicators,source_mae={k:dict(episodes=len(v),model=float(np.mean(v))) for k,v in source_errors.items()},per_task={t:dict(model_mae=float(np.mean(v)),constant_mae=float(np.mean(all_constant_errors[t])),episodes=len(v)) for t,v in per_task_errors.items()},adaptation='fixed0.5/0.5 separately legal-projected same-family OOF ensemble; latest-only nonnegative calibration',ensemble_weights=[.5,.5],prior_corpus_sha256=old_report['manifest_sha256'],latest_cohort_sha256=corpus.get('cohort_sha256'),repair_index_sha256=corpus.get('children_sha256'),ensemble_checkpoint_sha256=model_hashes,primary_fit_receipt_sha256=sha(a.primary/'fit-receipt.json'),prior_value_report_sha256=sha(a.prior/'value-report.json'),ensemble_comparison_sha256=sha(a.output/'comparison.json'),fit_receipt_sha256=sha(a.output/'fit-receipt.json'),projection_gates=production_checks)
        write(a.output/'value-report.json',report)
        try:verify_published(a,es,reports,model_hashes)
        except Exception:
            for name in ('value-labels.npz','value-report.json'):(a.output/name).rename(a.output/('rejected-'+name))
            raise
    np.savez_compressed(a.output/'diagnostic-predictions.npz',**{f'values_{i}':v for i,v in predictions.items()});print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
