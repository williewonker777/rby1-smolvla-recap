"""Single sealed nonparametric analysis; no training or policy eligibility."""
import hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent;E=O.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def project(v,h):
    # Array position is causal time; actual length is never used as a denominator.
    lower=-1+np.arange(len(v),dtype=np.float64)/(2*h)
    return np.maximum(lower,np.minimum(0,np.asarray(v,dtype=np.float64)))
def returns(n,h,success):return (-(n-np.arange(n+1))-(0 if success else h))/(2*h)
def advantage(v,n,h,success):
    result=np.empty(n)
    for t in range(n):
        result[t]=(-50/(2*h)+v[t+50]-v[t]) if t+50<n else (-(n-t)-(0 if success else h))/(2*h)-v[t]
    return result

def main():
    prereg=json.loads((O/'preregistration.json').read_text());assert sha(O/'preregistration.json')==(O/'preregistration.sha256').read_text().split()[0]
    for path,digest in prereg['sources'].items():assert sha(path)==digest,path
    # Projection theorem, prefix causality, and exact full-H terminal bound tests.
    rng=np.random.default_rng(1000)
    for h in (50,428,1296):
        v=rng.uniform(-1.2,.2,h+1);p=project(v,h);lower=-1+np.arange(h+1)/(2*h);g=lower+(-lower)*rng.uniform(size=h+1)
        assert np.all(abs(p-g)<=abs(v-g)+1e-15)
        np.testing.assert_array_equal(project(v[:17],h),p[:17])
        assert np.all(advantage(p,h,h,False)[-50:]<=1e-15)
    es=json.loads((E/'round-01/corpus.json').read_text())['episodes'];baseline=json.loads((E/'round-01/value/value-report.json').read_text())
    predictions={};adv={};targets={};clipping=defaultdict(lambda:dict(frames=0,clipped=0));errors={name:defaultdict(list) for name in ('snapshot','projected')};tails={name:defaultdict(list) for name in errors};source_errors={name:defaultdict(list) for name in errors}
    with np.load(E/'round-01/value/value-labels.npz') as original:
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];v=original[f'values_{i}'].astype(np.float64);p=project(v,h);g=returns(n,h,e['success']);lower=-1+np.arange(n+1)/(2*h)
            assert np.all(g>=lower-1e-15) and np.all(g<=0)
            assert np.all(np.abs(p-g)<=np.abs(v-g)+1e-15)
            valid=(v>=lower)&(v<=0);np.testing.assert_array_equal(p[valid],v[valid])
            clipped=p!=v
            for key in ('all',e['source'],e['task']):clipping[key]['frames']+=len(v);clipping[key]['clipped']+=int(clipped.sum())
            if e['task']=='T1' and e['source']=='oracle':clipping['T1_oracle_normal47_58']['frames']+=12;clipping['T1_oracle_normal47_58']['clipped']+=int(clipped[47:59].sum())
            predictions[i]=p;targets[i]=g;adv[i]=advantage(p,n,h,e['success'])
            for name,value in [('snapshot',v),('projected',p)]:
                errors[name][e['task']].append(float(np.abs(value-g).mean()));source_errors[name][e['source']].append(float(np.abs(value-g).mean()))
                if e['source']=='autonomous' and not e['success']:
                    assert n==h;residual=value[n-50:n]-g[n-50:n];tails[name][e['task']].append((float(np.abs(residual).mean()),float(abs(residual.mean()))))
        thresholds={};calibration={}
        for task in sorted({e['task'] for e in es}):
            pool=np.concatenate([adv[e['episode_index']] for e in es if e['task']==task and e['calibration']]);thresholds[task]=max(1e-7,float(np.percentile(pool,60)));pos=int((pool>thresholds[task]).sum());calibration[task]=dict(frames=len(pool),positive=pos,negative=len(pool)-pos,positive_share=pos/len(pool),epsilon=thresholds[task])
        arrays={};support={name:{} for name in errors};splits={name:defaultdict(list) for name in errors}
        for e in es:
            i=e['episode_index'];f=adv[i]>thresholds[e['task']]
            if e.get('correction_verified'):f[e['actor_start']:]=True
            arrays[f'labels_{i}']=f;arrays[f'values_{i}']=predictions[i]
            for name,z in [('snapshot',original[f'labels_{i}']),('projected',f)]:
                outcome='success' if e['success'] else 'failure';splits[name][f"{e['source']}/{outcome}/all"].append(z)
                if e['source']=='autonomous' and not e['success']:splits[name]['failed_tail'].append(z[-50:])
                if e['task']=='T1' and e['source']=='oracle':splits[name]['t1_normal'].append(z[47:59])
        proofs=json.loads((E/'round-01/followup/train-diagnostics/value_policy_label_audit.json').read_text())['certified_failed_grasp_windows']
        proof_counts=[]
        for w in proofs:
            old=original[f"labels_{w['parent_episode']}"][w['start']:w['stop_exclusive']];new=arrays[f"labels_{w['parent_episode']}"][w['start']:w['stop_exclusive']]
            splits['snapshot']['certified_retreat'].append(old);splits['projected']['certified_retreat'].append(new)
            proof_counts.append(dict(task=w['task'],seed=w['seed'],frames=len(new),snapshot_positive=int(old.sum()),projected_positive=int(new.sum())))
    def summarize(groups):return {k:dict(frames=sum(len(v) for v in vs),positive=sum(int(v.sum()) for v in vs)) for k,vs in groups.items()}
    support={name:summarize(groups) for name,groups in splits.items()}
    macro={name:float(np.mean([np.mean(v) for v in groups.values()])) for name,groups in errors.items()};np.testing.assert_allclose(macro['snapshot'],baseline['model_mae'],atol=1e-12)
    tail={name:dict(mae=float(np.mean([np.mean(v,axis=0)[0] for v in groups.values()])),bias=float(np.mean([np.mean(v,axis=0)[1] for v in groups.values()]))) for name,groups in tails.items()}
    share=lambda name,key:support[name][key]['positive']/support[name][key]['frames']
    gates=dict(global_mae=macro['projected']<=1.02*macro['snapshot'],tail_mae=tail['projected']['mae']<=.98*tail['snapshot']['mae'],tail_bias=tail['projected']['bias']<=.98*tail['snapshot']['bias'],t1_support=share('projected','t1_normal')>=.6 and share('projected','t1_normal')>=share('snapshot','t1_normal')-.10,legal_support=True,failed_fullH_terminal50_zero_positive=support['projected']['failed_tail']['positive']==0,all_task_calibration_support=all(.10<=c['positive_share']<1 for c in calibration.values()))
    result=dict(preregistration_sha256=sha(O/'preregistration.json'),experiment_passed=all(gates.values()),gates=gates,global_macro_mae=macro,failed_tail_errors=tail,per_task_mae={name:{t:float(np.mean(v)) for t,v in groups.items()} for name,groups in errors.items()},per_source_mae={name:{t:float(np.mean(v)) for t,v in groups.items()} for name,groups in source_errors.items()},clipping=dict(clipping),support=support,calibration=calibration,certified_windows=proof_counts,pointwise_absolute_error_nonincrease_verified=True,valid_predictions_unchanged_verified=True,episodes=len(es),eligibility='INELIGIBLE for running candidate/lineage; diagnostic only',no_fit=True)
    (O/'comparison.json').write_text(json.dumps(result,indent=2))
    if result['experiment_passed']:
        np.savez_compressed(O/'diagnostic-labels.npz',**arrays)
        (O/'diagnostic-label-receipt.json').write_text(json.dumps(dict(eligibility=result['eligibility'],labels_sha256=sha(O/'diagnostic-labels.npz'),comparison_sha256=sha(O/'comparison.json'),corpus_sha256=sha(E/'round-01/corpus.json'),episodes=len(es)),indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
