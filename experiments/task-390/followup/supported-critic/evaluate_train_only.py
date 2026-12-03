"""Independent saved-checkpoint prediction/label reconstruction and sealed criteria."""
import hashlib,json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
OUT=Path(__file__).resolve().parent;E=OUT.parents[1]
W=E.parents[1]/'workspaces/task-387-rby1-smolvla-recap'
sys.path[:0]=[str(W/'lightwheel_rby1_transfer/vla_lab/scripts')]
from recap_value import normalized_returns

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def summarize(es,values):
    errors=defaultdict(list);bias=defaultdict(list)
    for e in es:
        if e['source']!='autonomous' or e['success']:continue
        n=e['preterminal_actions'];target=normalized_returns(n,e['horizon'],False)[n-50:n]
        residual=values[f"values_{e['episode_index']}"][n-50:n]-target
        errors[e['task']].append(float(np.abs(residual).mean()));bias[e['task']].append(float(abs(residual.mean())))
    per={t:dict(mae=float(np.mean(v)),absolute_episode_bias=float(np.mean(bias[t])),episodes=len(v)) for t,v in errors.items()}
    return dict(macro_mae=float(np.mean([v['mae'] for v in per.values()])),macro_absolute_episode_bias=float(np.mean([v['absolute_episode_bias'] for v in per.values()])),per_task=per)
def count(v):return dict(positive=int(np.count_nonzero(v)),frames=len(v))
def main():
    torch.set_num_threads(2)
    prereg=json.loads((OUT/'preregistration.json').read_text())
    assert sha(OUT/'preregistration.json')==(OUT/'preregistration.sha256').read_text().split()[0]
    for path,digest in prereg['hashes'].items():assert sha(path)==digest,path
    es=json.loads((E/'round-01/corpus.json').read_text())['episodes']
    baseline=json.loads((E/'round-01/value/value-report.json').read_text());candidate=json.loads((OUT/'value/value-report.json').read_text())
    assert baseline['family_folds']==candidate['family_folds']
    assert candidate['updates_per_fold']==1600
    for f in candidate['folds']:assert not set(f['train_families'])&set(f['test_families'])
    models={}
    for fold in (0,1):
        saved=torch.load(OUT/f'value/value-fold-{fold}.pt',map_location='cpu',weights_only=False)
        model=nn.Sequential(nn.Linear(603,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201));model.load_state_dict(saved['model']);model.eval()
        assert sum(p.numel() for p in model.parameters())==prereg['capacity']['horizon_parameters']
        models[fold]=(model,saved['mean'],saved['std'])
    proof_path=E/'round-01/followup/train-diagnostics/value_policy_label_audit.json'
    proofs=json.loads(proof_path.read_text())['certified_failed_grasp_windows']
    with np.load(E/'round-01/value/value-labels.npz') as old,np.load(OUT/'value/value-labels.npz') as new:
        assert sha(OUT/'value/value-labels.npz')==candidate['labels_sha256']
        recomputed={};max_prediction_error=0.;support_violations=0;observation_count=0
        for e in es:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];v=new[f'values_{i}'].astype(np.float64);f=new[f'labels_{i}']
            with np.load(E/'cache/features'/f'{i:04d}.npz') as cache:
                assert str(cache['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
                x=cache['x'];t=np.arange(len(x))
                # Independently build official clock with NumPy, not fit helper or episode length.
                z=np.concatenate([x,np.arange(len(x),dtype=np.float32)[:,None]/e['horizon']],axis=1)
            task=np.zeros((len(z),10),np.float32);task[:,int(e['task'][1:])-1]=1
            z=torch.from_numpy(np.concatenate([z,task],axis=1));model,mean,std=models[candidate['family_folds'][e['family']]]
            with torch.no_grad():unit=(model((z-mean)/std).softmax(-1)*torch.linspace(0,1,201)).sum(-1).numpy().astype(np.float64)
            lower=-1+np.arange(n+1,dtype=np.float64)/(2*h)
            pred=lower+(-lower)*np.clip(unit,0,1)
            support_violations+=int(((v<lower-1e-7)|(v>1e-7)).sum());observation_count+=len(v)
            max_prediction_error=max(max_prediction_error,float(np.max(np.abs(pred-v))));np.testing.assert_allclose(pred,v,rtol=0,atol=1e-6)
            # Explicit terminal-aware return, independent of terminal_advantages helper.
            advantage=np.empty(n)
            for t in range(n):
                advantage[t]=(-50/(2*h)+v[t+50]-v[t]) if t+50<n else (-(n-t)-(0 if e['success'] else h))/(2*h)-v[t]
            recomputed[i]=advantage
            expected=advantage>candidate['thresholds'][e['task']]
            if e.get('correction_verified'):expected[e['actor_start']:]=True
            np.testing.assert_array_equal(expected,f)
        for task,threshold in candidate['thresholds'].items():
            pool=np.concatenate([recomputed[e['episode_index']] for e in es if e['task']==task and e['calibration']])
            np.testing.assert_allclose(max(1e-7,float(np.percentile(pool,60))),threshold,atol=1e-7)
        tails={name:summarize(es,z) for name,z in [('snapshot',old),('supported',new)]}
        support={}
        for name,z in [('snapshot',old),('supported',new)]:
            grasp=np.concatenate([z[f"labels_{e['episode_index']}"][47:59] for e in es if e['task']=='T1' and e['source']=='oracle'])
            failed=np.concatenate([z[f"labels_{e['episode_index']}"][-50:] for e in es if e['source']=='autonomous' and not e['success']])
            proof_flags=np.concatenate([z[f"labels_{w['parent_episode']}"][w['start']:w['stop_exclusive']] for w in proofs])
            support[name]=dict(t1_normal=count(grasp),failed_terminal50=count(failed),certified_empty_retreats=count(proof_flags))
        positive_splits={}
        for name,z in [('snapshot',old),('supported',new)]:
            groups=defaultdict(list)
            for e in es:
                n=e['preterminal_actions'];f=z[f"labels_{e['episode_index']}"];src=e['source'];outcome='success' if e['success'] else 'failure'
                groups[f'{src}/{outcome}/all'].append(f)
                groups[f'{src}/{outcome}/terminal50'].append(f[-50:])
                if src=='scripted_recovery':groups[f'{src}/{outcome}/executed_suffix'].append(f[e['actor_start']:])
                if src=='autonomous' and not e['success']:assert n==e['horizon']
            positive_splits[name]={key:count(np.concatenate(values)) for key,values in groups.items()}
        proof_counts=[dict(task=w['task'],seed=w['seed'],snapshot=count(old[f"labels_{w['parent_episode']}"][w['start']:w['stop_exclusive']]),horizon=count(new[f"labels_{w['parent_episode']}"][w['start']:w['stop_exclusive']])) for w in proofs]
    ratio=lambda name:tails['supported'][name]/tails['snapshot'][name]
    oldshare=support['snapshot']['t1_normal']['positive']/600;newshare=support['supported']['t1_normal']['positive']/600
    gates=dict(global_mae=candidate['model_mae']<=1.02*baseline['model_mae'],tail_mae=ratio('macro_mae')<=.98,tail_bias=ratio('macro_absolute_episode_bias')<=.98,t1_support=newshare>=.60 and newshare>=oldshare-.10)
    def share(model,key):
        c=support[model][key];return c['positive']/c['frames']
    gates['legal_support']=support_violations==0
    gates['failed_fullH_terminal50_zero_positive']=support['supported']['failed_terminal50']['positive']==0
    gates['all_task_calibration_support']=all(c['positive']/c['frames']>=.10 and 0<c['positive']<c['frames'] for c in candidate['calibration'].values())
    result=dict(preregistration_sha256=sha(OUT/'preregistration.json'),experiment_passed=all(gates.values()),gates=gates,
        global_macro_mae=dict(snapshot=baseline['model_mae'],supported=candidate['model_mae'],ratio=candidate['model_mae']/baseline['model_mae']),
        positive_splits=positive_splits,failed_terminal50=tails,support=support,certified_windows=proof_counts,checkpoint_predictions_verified=len(es),labels_reconstructed=len(es),max_prediction_error=max_prediction_error,
        support_violations=support_violations,observation_count=observation_count,calibration=candidate['calibration'],parameters=prereg['capacity'],eligibility='none for current actor/finalist; train-only experiment',candidate_frozen_training_gate=candidate['viable'],
        artifact_sha256={str(p):sha(p) for p in [OUT/'value/value-report.json',OUT/'value/value-labels.npz',proof_path]})
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
