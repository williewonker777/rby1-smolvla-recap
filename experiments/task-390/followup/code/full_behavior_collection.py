"""Gate balanced next-RECAP acquisition on a *scientific* fail, never an operational timeout."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from build_recap_mixed import rollout_records
from next_behavior_collection import E, D, R, TASKS, SEEDS, verify as verify_pilot, load, need, save_new, sha

PLAN=R/'full-registration.json'
H=E/'fixtures/eval_horizons.json'


def _audit_terminal_trials(phase, recorded):
    # Import unchanged round01 verification code lazily and require real simulator evidence
    # before the reserved cohort becomes authorized. A pair of matching status JSONs is not enough.
    import evaluate_iteration as ev
    from verify_promotion import paired
    import numpy as np
    plan=ev.getplan(D)
    lineage=load(D/'lineage-verification.json')
    need(lineage['candidate_sha256']==plan['policies']['candidate']['model_sha256'], 'scientific candidate differs from sealed lineage')
    step='screen' if phase=='screen' else 'confirm'
    totals=ev.audit_phase(D,step,True)
    ext=D/step
    evs={}
    for arm in ('candidate','R1','B0'):
        for t in TASKS:
            file=E/'logs'/f'eval-{D.name}-{step}-{arm}-{t}-usage.json'
            meter=load(file); rec=load(ext/arm/t/'receipt.json')
            need(meter['command']==rec['command'] and meter['exit_code']==0 and meter['error'] is None
                 and meter['samples']>0 and meter['device_peak_mib']<=15000 and rec['completed'] is True
                 and plan['created_unix_ns'] <= rec['created_unix_ns'] <= rec['completed_unix_ns'],
                 'unverified policy-evaluation runtime '+arm+'/'+t)
            evs[file.name]=sha(file)
    if phase=='screen':
        need(recorded['totals']==totals and recorded['selection_only'] is True
             and not (totals['candidate']>totals['R1'] and totals['candidate']>=totals['B0'])
             and not (D/'nomination.json').exists(),'reevaluated screen did not reject')
    else:
        n=load(D/'nomination.json')
        need(n['candidate_sha256']==lineage['candidate_sha256'] and n['frozen_before_confirmation']
             and recorded['scores']==totals and recorded['confirm_tree_sha256']==ev.sha_tree(ext)[0], 'confirmation changed')
        matrices={a:np.array([[r['success'] for r in load(ext/a/t/'episodes.json')] for t in TASKS], float)
                  for a in ('candidate','R1','B0')}
        need(all(v.shape==(10,20) for v in matrices.values()), 'confirmation incomplete')
        r=paired(matrices['candidate'],matrices['R1']); b=paired(matrices['candidate'],matrices['B0'])
        need(recorded['candidate_vs_R1_pp']==list(r) and recorded['candidate_vs_B0_pp']==list(b)
             and not (r[0]>=4.999999 and r[1]>0 and b[0]>=0 and b[1]>-5),'reevaluated confirmation did not reject')
    return {'plan_sha256':sha(D/'plan.json'),'policy_trial_tree_sha256':ev.sha_tree(ext)[0],
            'validated_meters_sha256':hashlib.sha256(json.dumps(evs,sort_keys=True).encode()).hexdigest(),
            'validated_tasks':len(evs)}

def trigger():
    """Eligible condition is a completed, preregistered rejected candidate, not partial outcomes."""
    for phase in ('screen','confirmation'):
        f=D/f'scientific-failure-{phase}.json'
        if not f.is_file():
            continue
        doc=load(f)
        need(doc['kind']=='recap-scientific-failure-v1' and doc['phase']==phase and doc['no_public_evaluation_performed'], 'not a terminal scientific failure')
        report=D/('screen-report.json' if phase=='screen' else 'confirmation-threshold-report.json')
        need(report.is_file() and load(report)==doc['details'], 'unbound complete report')
        evidence=doc['details']
        if phase=='screen':
            need(evidence['criterion_passed'] is False, 'screen did not fail')
        else:
            need(evidence['passed'] is False and (D/'nomination.json').is_file(), 'confirmation did not fail')
        return {'phase':phase,'receipt_sha256':sha(f),'report_sha256':sha(report),
                'independent_policy_trial_audit':_audit_terminal_trials(phase,evidence)}
    return None


def register():
    parent=verify_pilot()
    tr=trigger()
    need(tr is not None,'full acquisition waits for an actual completed science gate failure')
    no_eval_overlap=all(set(s).isdisjoint(range(9000,10000)) for s in parent['reserved_full_train_cohort'].values())
    need(no_eval_overlap and parent['reserved_full_train_cohort']=={t:list(SEEDS) for t in TASKS}, 'cohort changed')
    doc=dict(kind='full-next-recap-train-acquisition-v1',phase_trigger=tr,seed_population=parent['reserved_full_train_cohort'],
             retained_pilot_only_registration_sha256=sha(R/'registration.json'),
             declared_before_remaining_trials=True,scan_training_only=True,baseline_replaced=False,
             behavior_policy=parent['previous_specialist_policy'],output=parent['output'],
             code_sha256=sha(Path(__file__)),registered_unix_ns=time.time_ns())
    save_new(PLAN,doc)
    print('REGISTER_FULL_TRAIN_COHORT',sha(PLAN))


def verify():
    pilot=verify_pilot()
    d=load(PLAN)
    need(d['code_sha256']==sha(Path(__file__)) and d['phase_trigger']==trigger()
         and d['retained_pilot_only_registration_sha256']==sha(R/'registration.json') and
         d['seed_population']==pilot['reserved_full_train_cohort'] and d['behavior_policy']==pilot['previous_specialist_policy'] and
         d['output']==pilot['output'], 'full training acquisition contract drift')
    return d


def inspect_task(t, d):
    horizon=load(H)[t]
    seeds=d['seed_population'][t]
    records=[]
    for seed in seeds:
        root=Path(d['output'])/'train'/t/f'seed-{seed}'
        f=root/'manifest.json'; m=load(f)
        need(m['policy']==d['behavior_policy'] and m['n_action_steps']==50, 'unexpected behavior policy')
        if f.stat().st_mtime_ns<d['registered_unix_ns']:
            pilot=load(R/'receipts'/f'{t}.json')
            need(seed==pilot['seed'] and pilot['manifest_sha256']==sha(f),'unregistered preexisting rollout')
        [a]=rollout_records(root,t,seed,horizon)
        records.append(dict(task=t,seed=seed,split='train',original_success=a['success'],
                            actions=a['row_count'],episode_dir=str(root),manifest_sha256=sha(f),
                            execution_sha256=sha(root/'execution.npz'),terminal_sha256=sha(root/'terminal_observation.npz'),
                            numeric_sha256=a['numeric_sha256'],behavior_policy_sha256=d['behavior_policy']['sha256']))
    return records


def audit(t):
    d=verify(); a=inspect_task(t,d)
    f=R/'full-task-receipts'/f'{t}.json'
    if f.exists():
        need(load(f)['episodes']==a,'existing complete task receipt no longer matches')
    else:
        save_new(f,dict(kind='sealed-next-recap-train-task-v1',registration_sha256=sha(PLAN),episodes=a))
    print('NEXT_TRAIN_TASK_VERIFIED',t,len(a),sum(e['original_success'] for e in a))


def finalize():
    d=verify()
    a=[]
    for t in TASKS:
        rf=load(R/'full-task-receipts'/f'{t}.json')
        need(rf['registration_sha256']==sha(PLAN) and rf['episodes']==inspect_task(t,d),'changed per-task cohort')
        a.extend(rf['episodes'])
    need(len(a)==50 and len({(e['task'],e['seed']) for e in a})==50,'incomplete matched task/seed cohort')
    save_new(R/'full-train-cohort.json',dict(kind='sealed-next-recap-train-cohort-v1',episodes=a,
            registration_sha256=sha(PLAN),calibration_cohort={t:list(SEEDS) for t in TASKS},
            rollouts_complete=True,has_scripted_interventions=False,eligible_for_policy_evaluation=False))
    print('NEXT_TRAIN_COHORT_VERIFIED',len(a),sum(e['original_success'] for e in a))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='op',required=True)
    for i in ('register','verify','finalize'):
        sub.add_parser(i)
    sub.add_parser('audit').add_argument('task',choices=TASKS)
    arg=p.parse_args()
    if arg.op=='register':register()
    elif arg.op=='verify': verify()
    elif arg.op=='finalize':finalize()
    else: audit(arg.task)
