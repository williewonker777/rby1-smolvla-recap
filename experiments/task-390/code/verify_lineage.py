"""Recompute all scientific prerequisites for nomination, not an assertion-filled memo."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess
import time
import numpy as np
from iter_recap_value import fold_for
from recap_value import terminal_advantages, normalized_returns, oof_macro_gate

E=Path(__file__).resolve().parents[1]
W=(E/'../../workspaces/task-387-rby1-smolvla-recap').resolve()
D=E/'round-01'
A=E/'anchor-ready'; M=D/'specialist-ready'
V=D/'value'
J=lambda p:json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def need(x,msg):
    if not x: raise ValueError(msg)


def ssum(f,cwd=None):
    subprocess.run(['sha256sum','-c','--quiet',str(f)],cwd=cwd,check=True)


def main():
    from collect_recap_rollouts import policy_identity
    import torch
    from torch import nn
    torch.set_num_threads(2)
    protocol=J(E/'protocol.json')
    audit=J(E/'branch-index.json')
    need(audit['complete'] and audit['audit_code_sha256']==sha(E/'code/audit_acquisition.py') and audit['protocol_sha256']==sha(E/'protocol.json'),'unsealed branch audit')
    ssum(E/'registration.sha256',E)
    for f in ('evaluation-fixtures','scene-fixtures'): ssum(W/'score-recovery-20261126/checkout'/f'{f}.sha256')
    ssum(W/'delivery-final/R1-DEPLOY.sha256',W/'runs/recap-pair/R1/deploy/pretrained_model')
    b0=W/'runs/B0-oracle-25000/checkpoints/025000/pretrained_model'
    need(policy_identity(b0)['sha256']=='ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33','B0 identity')
    ancestors=J(A/'actor_run.json'); spe=J(M/'actor_run.json')
    models=[(base/'deploy/pretrained_model',J(base/'norm-parity.json'),J(base/'cpu-smoke.json')) for base in (A,M)]
    for model,proof,smoke in models:
        need(smoke['passed'] and smoke['device']=='cpu' and smoke['raw_ready_max_action_difference']<=1.e-6 and smoke['raw_ready_preprocessed_state_equal'] and proof['model_sha256']==sha(model/'model.safetensors'),'deployment not validated')
        for op,needle in [('normalizer','pre'),('unnormalizer','post')]:
            [f]=model.glob(f'policy_{needle}processor*normalizer*.safetensors')
            [b]=b0.glob(f'policy_{needle}processor*normalizer*.safetensors')
            need(sha(f)==sha(b)==proof[op]['accepted_sha256'],'norm drift')
    need(ancestors['steps']==750 and ancestors['optimizer_consumed_counts']['oracle']==12000
         and ancestors['initial_model_sha256']==sha(b0/'model.safetensors') and spe['stage']=='specialist'
         and spe['steps']==1500 and spe['optimizer_consumed_counts']['updates']==1500
         and spe['initial_model_sha256']==ancestors['model_sha256']==models[0][1]['model_sha256']!=spe['model_sha256']==models[1][1]['model_sha256'],'anchor or specialist budget/lineage')
    c=spe['optimizer_consumed_counts']
    need(sum(c[k] for k in ('oracle','autonomous','scripted_recovery'))==16*1500 and c['verified_script']==c['scripted_recovery']>0
         and c['verified_script_positive']+c['verified_script_dropout']==c['verified_script']
         and sum(c[f'task:T{i}'] for i in range(1,11))==24000 and all(c[f'task:T{i}']>0 for i in range(1,11)),'optimizer consumption')
    corpus=D/'corpus.json'; es=J(corpus)['episodes']; vh=V/'value-report.json'; v=J(vh); labs=V/'value-labels.npz'
    need(v['production_scope'] and v['viable'] and v['manifest_sha256']==sha(corpus)==spe['manifest_sha256']
         and v['labels_sha256']==sha(labs)==spe['labels_sha256'] and sha(vh)==spe['value_report_sha256'],'unbound production critic')
    base_ledger=J(W/'datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED/recap_manifest.json')['episodes']
    need(len(base_ledger)==700 and len(es)<=1000 and [e['episode_index'] for e in es]==list(range(len(es))),'cumulative corpus length')
    for src,e in zip(base_ledger,es):
        need(all(e[k]==src[k] for k in ('numeric_sha256','source','task','seed','success','preterminal_actions','row_count','row_start')),'historical partition drift')
    tasks=protocol['new_acquisition']['tasks']; seeds=set(range(4025,4030))
    parents=[e for e in es[700:] if e['source']=='autonomous']; branches=[e for e in es if e['source']=='scripted_recovery']
    need(len(parents)==65 and len(set(e['family'] for e in parents))==65 and len(branches)==len(audit['accepted'])+len(audit['failed_interventions']) and len(es)==765+len(branches),'new corpus missing records')
    ledger={r['path']:r for r in audit['records'] if r['cut'] is not None}
    for e in branches:
        r=ledger[str(Path(e['dataset_root']).parent)]
        need((e['actor_start'],e['preterminal_actions'],e['success'],e['correction_verified'])==(r['cut'],r['actions'],r['success_original'],r['success_original'])
             and e['branch_manifest_sha256']==r['all_files_sha256']['manifest.json']
             and e['terminal_sha256']==r['all_files_sha256']['terminal_observation.npz'],'branch teacher/outcome/terminal mismatch')
        need(not e['calibration'],'teacher entering percentile threshold')
    need(sum(c.get('episode:'+str(e['episode_index']),0) for e in es)==16*1500, 'episode-level draw accounting')
    fresh_draws=0; verified_draws=0; fresh_global={}
    for e in branches:
        i=e['episode_index']; used=c.get(f'verified_episode:{i}',0)
        need(used==c.get(f'episode:{i}',0) and (e['correction_verified'] or used==0),'invalid script optimizer draw')
        verified_draws+=used
        origin=ledger[str(Path(e['dataset_root']).parent)]
        if origin['evidence']=='new' and e['correction_verified']:
            fresh_global[str(i)]=dict(family=e['family'],draws=used)
            fresh_draws+=used
    need(verified_draws==c['verified_script'] and fresh_draws>0,'no actual draw from newly successful repairs')
    for t in tasks:
        need({e['seed'] for e in parents if e['task']==t and e['calibration']}==seeds and sum(e['task']==t for e in es)<=100,'new task cohort/cap')
    oracle_keys={(x["task"],x["seed"]) for x in base_ledger if x["source"]=="oracle"}
    need(all(e['family']==f"{e['task']}:{e['seed']}" and ((e['task'],e['seed']) in oracle_keys if e['source']=='oracle' else e['seed'] in range(4000,4030)) for e in es),'outside train families')
    need({e['family']:fold_for(e['family']) for e in es}==v['family_folds'],'OOF grouping')
    sc=[]; adv={}; stored={}; calib={}; records=[]
    with np.load(labs,allow_pickle=False) as z:
        for fr in v['folds']:
            f=fr['fold']; tr=[e for e in es if fold_for(e['family'])!=f]; te=[e for e in es if fold_for(e['family'])==f]
            tf={e['family'] for e in te}; rf={e['family'] for e in tr}
            need(not (tf&rf) and set(fr['train_families'])==rf and set(fr['test_families'])==tf,'leaky folds')
            ck=V/f'value-fold-{f}.pt'; chk=torch.load(ck,map_location='cpu',weights_only=True)
            net=nn.Sequential(nn.Linear(602,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201))
            net.load_state_dict(chk['model']); net.eval()
            check=Counter()
            for e in te:
                i=e['episode_index']; n=e['preterminal_actions']; t=e['task']
                val=z[f'values_{i}']; y=z[f'labels_{i}']
                need(val.shape==(n+1,) and y.shape==(n,) and np.isfinite(val).all(),'endpoint shape')
                truth=normalized_returns(n,e['horizon'],e['success'])
                adv[i]=terminal_advantages(val,n,e['horizon'],e['success'],50); stored[i]=y
                records.append(dict(task=t,episode_id=str(i),targets=truth,predictions=val,training_fold_mean=fr['task_constants'][t]))
                # Cross-check each OOF checkpoint at the first, middle, and last observed instant of every episode.
                pts=[0,n//2,n]
                with np.load(E/'cache/features'/f'{i:04d}.npz',allow_pickle=False) as cache:
                    x=torch.from_numpy(cache['x'][pts]); taskvec=torch.nn.functional.one_hot(torch.full((3,),int(t[1:])-1),10).float()
                    with torch.inference_mode():
                        out=(net((torch.cat((x,taskvec),1)-chk['mean'])/chk['std']).softmax(-1)*torch.linspace(-1,0,201)).sum(-1).numpy()
                    need(np.allclose(val[pts],out,rtol=1.e-5,atol=3.e-6),'unreproducible held-out predictions')
                check[t]+=1
            sc.append(dict(fold=f,weights_sha256=sha(ck),checked_episodes=sum(check.values())))
        gate=oof_macro_gate(records)
        need(gate['passed'] and np.isclose(gate['model_mae'],v['model_mae']) and np.isclose(gate['constant_mae'],v['constant_mae']),'OOF viability')
        for t in tasks:
            support=np.concatenate([adv[e['episode_index']] for e in es if e['task']==t and e['calibration']])
            eps=float(np.percentile(support,60))
            need(np.isclose(eps,v['thresholds'][t]),'non-current calibration')
            calib[t]=dict(frames=len(support),positive=int((support>eps).sum()),epsilon=eps)
            for e in (r for r in es if r['task']==t):
                i=e['episode_index']; flags=adv[i]>eps
                if e['source']=='scripted_recovery' and e['correction_verified']: flags[e['actor_start']:]=True
                need(np.array_equal(flags,stored[i]),'indicator mismatch')
    doc=dict(kind='recap-scientific-lineage-audit',created_unix_ns=time.time_ns(),fresh_verified_repairs=audit['fresh_verified_repairs'],
             new_autonomous_episodes=len(audit['new_parents']),critic_refit_passed=True,actor_consumed_corrections=c['verified_script'],new_verified_script_draws=fresh_draws,newly_verified_episodes=fresh_global,
             all_train_only=True,same_parent_child_fold=True,canonical_eval_hashes_pass=True,fixed_anchor_sha256=ancestors['model_sha256'],
             candidate_sha256=spe['model_sha256'],candidate_policy_identity=policy_identity(models[1][0]),
             corpus_episodes=len(es),corpus_sha256=sha(corpus),protocol_sha256=sha(E/'protocol.json'),branch_index_sha256=sha(E/'branch-index.json'),
             value_report_sha256=sha(vh),labels_sha256=sha(labs),actor_run_sha256=sha(M/'actor_run.json'),candidate_cpu_smoke_sha256=sha(M/'cpu-smoke.json'),
             checked_oof=sc,calibration=calib,gate=dict(model_mae=gate['model_mae'],constant_mae=gate['constant_mae']))
    out=D/'lineage-verification.json'; need(not out.exists(),'use a new output for a new candidate')
    with out.open('x') as f: json.dump(doc,f,indent=2)
    print('LINEAGE_VERIFIED',len(es),c['verified_script'],len(records))


if __name__=='__main__':
    main()
