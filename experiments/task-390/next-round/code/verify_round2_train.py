"""Attest the latest physical data, projected critic, actual optimizer and deployment."""
import argparse
from collections import Counter
from pathlib import Path
import time
import numpy as np

from round2_repair import N,E,S,COHORT,TASKS,SEEDS,POLICY_MODEL, load, need, save_new, sha
from select_round2_value import selected_value_dir

B=E/'anchor-ready'
A=N/'specialist-ready'
C=N/'corpus.json'
MODEL=A/'deploy/pretrained_model'
PRIOR=S/'snapshots/appliances-three-audits/corpus.json'
REPAIRS=N/'repair-index.json'
REG=N/'actor-registration.json'
SOURCE=N/'specialist-source-registry.json'
ATTEST=N/'candidate-lineage-attestation.json'
BUDGET={'updates':1500,'warmup':100,'batch':16,'rng_seed':1000,'learning_rate':8e-6,'indicator_dropout':.3}
ARCH='same frozen positive-demo SmolVLA anchor; 70/25/5 examples, verified scripted suffix only'


def eligibility_files():
    root=selected_value_dir()
    labels=root/'value-labels.npz'; values=root/'value-report.json'; verification=root/'verification.json'
    v,z=load(values),load(verification)
    need(v['viable'] and v['production_scope'] and v['eligible_for_round2_training'] is True
         and v['manifest_sha256']==sha(C) and v['labels_sha256']==sha(labels)
         and z['exact_reconstructed_labels'] and z['exact_projected_predictions']
         and z['labels_sha256']==sha(labels) and z['value_report_sha256']==sha(values),
         'not a verified complete-latest-policy projected value fit')
    return v,z,labels,values,verification


def actor_preflight():
    anchor=B/'deploy/pretrained_model/model.safetensors'
    need(sha(anchor)=='f511d2dcbd2b859e6f64b018ff9eb6cffa1864e6a460c272768d052bc28eac2f'
         and load(B/'cpu-smoke.json')['passed'], 'fixed B0-derived anchor is not original')
    r=load(REPAIRS)
    c=load(COHORT)
    e=load(C)['episodes']
    old=load(PRIOR)['episodes']
    v,z,labels,report,verify=eligibility_files()
    need(r['complete'] and r['eligible_for_specialist'] and r['latest_cohort_sha256']==sha(COHORT)
         and r['valid_latest_behavior_rollouts']==50 and r['corrected_successes']>0
         and c['rollouts_complete'] and len(c['episodes'])==50,'latest real recoveries missing')
    need(len(old)==798 and 849<=len(e)<=1000 and z['verified_episodes']==len(e)
         and [x['episode_index'] for x in e]==list(range(len(e)))
         and max(Counter(x['task'] for x in e).values())<=100,'corpus count/budget mismatch')
    for before,after in zip(old,e):
        b={**before,'calibration':False}
        need(after==b, 'prior physical records changed other than disabling prior calibration')
    newest=[x for x in e if x['source']=='autonomous' and x['seed'] in SEEDS]
    parents={(x['task'],x['seed']):x for x in newest}
    auto={(x['task'],x['seed']):x for x in c['episodes']}
    need(len(newest)==len(parents)==len(auto)==50 and set(parents)==set(auto)
         and all(x['calibration']==(x in newest) for x in e),'calibration is not exclusively the newest 50')
    for key,x in parents.items():
        y=auto[key]
        need(x['dataset_root']==str(Path(y['episode_dir'])/'dataset') and
             (x['success'],x['preterminal_actions'],x['numeric_sha256'])==(y['original_success'],y['actions'],y['numeric_sha256']),
             'latest physical parent differs in corpus')
    child_rows={x['child']:x for x in r['records'] if x['cut'] is not None}
    expected={}
    for x in e:
        need(x['family']==f"{x['task']}:{x['seed']}" and 0<=x['seed']<4050 and
             x['task'] in TASKS and x['source'] in ('oracle','autonomous','scripted_recovery'),'nontraining source/seed')
        if x['source']=='scripted_recovery' and x['seed'] in SEEDS:
            path=str(Path(x['dataset_root']).parent)
            y=child_rows[path]
            need(not parents[x['task'],x['seed']]['success'] and x['family']==y['family']
                 and x['actor_start']==y['cut'] and x['preterminal_actions']==y['cut']+y['teacher_actions']
                 and x['numeric_sha256']==y['numeric_sha256'] and x['success']==y['original_success']
                 and x['correction_verified'] is x['success'], 'latest verified child differs from attempted replay')
            expected[path]=x
    need(set(child_rows)==set(expected), 'actual latest failed interventions or repairs omitted')
    from iter_recap_value import fold_for
    folds={x['family']:fold_for(x['family']) for x in e}
    need(v['family_folds']==folds and len(set(folds.values()))==2,'invalid OOF family fold receipt')
    files={'corpus':C,'labels':labels,'value_report':report,'value_independent_verification':verify,
           'latest_interventions':REPAIRS,'latest_behavior_cohort':COHORT,'prior_corpus':PRIOR,
           'anchor_model':B/'deploy/pretrained_model/model.safetensors','anchor_receipt':B/'actor_run.json',
           'actor_source':E/'code/train-lib/iter_recap_specialist.py','Round01_benchmark':E/'registration.sha256',
           'Round02_sources':N/'round2-source-seal.sha256', 'critic_method':N/'value-method-registration.json',
           'immutable_critic_choice':N/'value-selection.json'}
    return {k:{'path':str(f),'sha256':sha(f)} for k,f in files.items()},e,expected


def register():
    f,_,_=actor_preflight()
    need(not A.exists() and not (N/'specialist-raw').exists(),'candidate initialization already exists')
    save_new(REG,dict(kind='round2-single-specialist-train-v1',created_unix_ns=time.time_ns(),files=f,
                      budget=BUDGET,recipe=ARCH,frozen_behavior_model_sha256=POLICY_MODEL,
                      optimization_uses_training_only=True,no_other_finalist=True))
    print('ROUND2_ACTOR_REGISTERED',sha(REG))


def inspect_projected(corpus, labels, value):
    from recap_value import terminal_advantages
    with np.load(labels,allow_pickle=False) as z:
        for x in corpus:
            i,n,h,t=x['episode_index'],x['preterminal_actions'],x['horizon'],x['task']
            y=z[f'values_{i}']; fl=z[f'labels_{i}']
            need(y.shape==(n+1,) and fl.shape==(n,) and np.isfinite(y).all()
                 and (y>=-1+np.arange(n+1)/(2*h)-1e-7).all() and (y<=1e-7).all(), 'infeasible value or shape')
            eps=value['thresholds'][t]
            need(float(eps)>=1e-7,'nonpositive task threshold')
            expected=terminal_advantages(y,n,h,x['success'],50)>eps
            if x['source']=='scripted_recovery' and x['correction_verified']:
                expected[x['actor_start']:]=True
            need(np.array_equal(fl,expected),'indicator changed since independent projection')
            if not x['success'] and x['source']=='autonomous' and n==h:
                need(not np.any(fl[-50:]),'failed full-horizon tail treated as positive')


def attest():
    opened, corpus, new=actor_preflight()
    reg=load(REG)
    need(reg['files']==opened and reg['budget']==BUDGET,'actor plan/source drift')
    v,z,labels,report,verify=eligibility_files()
    inspect_projected(corpus,labels,v)
    r=load(A/'actor_run.json'); s=load(A/'cpu-smoke.json'); a=load(A/'norm-parity.json')
    n=r['optimizer_consumed_counts']; frozen=opened['anchor_model']['sha256']; model=sha(MODEL/'model.safetensors')
    need(r['kind']=='iter-recap-fresh-value-specialist' and r['stage']=='specialist' and r['steps']==r['optimizer_consumed_counts']['updates']==1500
         and r['batch_size']==16 and r['seed']==1000 and r['lr']==8e-6 and r['dropout']==.3
         and r['initial_model_sha256']==frozen!=model==r['model_sha256']
         and r['manifest_sha256']==opened['corpus']['sha256'] and r['labels_sha256']==opened['labels']['sha256']
         and r['value_report_sha256']==opened['value_report']['sha256'], 'trained artifact is not the registered specialist')
    need(n['oracle']+n['autonomous']+n['scripted_recovery']==24000
         and n['verified_script']==n['scripted_recovery']>0
         and n['verified_script_dropout']+n['verified_script_positive']==n['verified_script']
         and all(n[f'task:T{i}']>0 for i in range(1,11)), 'actual optimizer accounting')
    consume=lambda x: n.get(f"episode:{x['episode_index']}",0)
    verified=lambda x: n.get(f"verified_episode:{x['episode_index']}",0)
    need(sum(consume(x) for x in corpus)==24000 and
         sum(verified(x) for x in corpus if x['source']=='scripted_recovery')==n['verified_script']
         and all(consume(x)==verified(x) and (x['correction_verified'] or consume(x)==0)
                 for x in corpus if x['source']=='scripted_recovery'), 'failed scripted data reached actor or sequence was dropped')
    lc=sum(verified(x) for x in new.values() if x['correction_verified'])
    la=sum(consume(x) for x in corpus if x['source']=='autonomous' and x['seed'] in SEEDS)
    need(lc>0 and la>0 and r['initial_model_sha256']!=POLICY_MODEL,'next policy did not learn new latest rollouts and corrections from fixed anchor')
    for key in ('normalizer','unnormalizer'):
        b=B/'deploy/pretrained_model'/a[key]['base_file']
        ok=list(MODEL.glob('policy_'+('pre' if key=='normalizer' else 'post')+'processor*'+key+'*.safetensors'))
        need(len(ok)==1 and sha(ok[0])==a[key]['accepted_sha256']==sha(b),'changed original action/state normalization')
    need(s['passed'] and s['device']=='cpu' and s['raw_ready_max_action_difference']<=1e-6
         and s['raw_ready_preprocessed_state_equal'] and a['model_sha256']==model,'failed independent chunk/load check')
    m=load(E/'logs/round02-specialist-usage.json')
    need(m['exit_code']==0 and m['error'] is None and m['samples']>0 and m['device_peak_mib']<=15000,
         'metered training not complete')
    from evaluate_iteration import policy
    ident=policy(MODEL)
    doc={'kind':'round2-independent-specialist-source-registry-v1','bound_files':opened,
          'actor_registration_sha256':sha(REG),'actor_receipt_sha256':sha(A/'actor_run.json'),
          'deployment_cpu_smoke_sha256':sha(A/'cpu-smoke.json'),'meter_sha256':sha(E/'logs/round02-specialist-usage.json'),
          'created_unix_ns':time.time_ns(),'fixed_anchor_sha256':frozen,'all_train_only':True,
          'latest_verified_repair_draws':lc,'latest_autonomous_draws':la,'valid_latest_parents':50,
          'verified_policy_identity':ident,'train_episodes':len(corpus)}
    save_new(SOURCE,doc)
    save_new(ATTEST,dict(kind='recap-round2-candidate-lineage-v1',candidate_sha256=model,candidate_tree_sha256=ident['tree_sha256'],
                         verified=True,all_train_only=True,source_registry=str(SOURCE),source_registry_sha256=sha(SOURCE)))
    print('ROUND2_VERIFIED_SPECIALIST',len(corpus),lc,la,model)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('op',choices=('register','verify'))
    a=p.parse_args()
    (register if a.op=='register' else attest)()
