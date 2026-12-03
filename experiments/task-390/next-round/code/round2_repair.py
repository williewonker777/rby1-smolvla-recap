"""Autonomous replay/intervention for the latest, exclusively TRAIN R3 population.

The frozen collectors retain the physical simulator, proof, horizon and I/O
loop. This isolated adapter changes only the authorized TRAIN behavior cohort,
and composes the separately validated close/stall and partial fixture branches.
"""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np

N = Path(__file__).resolve().parents[1]
E = N.parent
S = E/'followup'
EXPL = S/'next-behavior'
REG = N/'repair-registration.json'
COHORT = EXPL/'full-train-cohort.json'
sys.path[:0] = [str(E/'code'), str(E/'code/train-lib'), str(S/'code')]
from collect_recap_rollouts import validate_observation, validate_saved_dataset  # noqa: E402
from build_recap_mixed import read_dataset  # noqa: E402
from qualify_repair import SHAPES, load, need, save_new, sha, verify_arrays  # noqa: E402

TASKS = tuple(f'T{i}' for i in range(1, 11))
SEEDS = tuple(range(4030, 4035))
POLICY_MODEL = '0418e74c3d07188c9d2c5f55a246c08bf12e8b8d9e36a39af9169c090a24913c'
COLLECTORS = {
    'grasp': E/'code/repair_round01_grasp.py',
    'fixture': E/'code/repair_round01_fixture.py',
    'component': E/'code/repair_round01_partial.py',
    'drawer': S/'code/iter_recap_drawer_followup.py',
    'microwave': S/'code/iter_recap_microwave_followup.py',
    'knob': S/'code/iter_recap_appliance_followup.py',
}
RECIPE = {
    'T1': ['grasp'], 'T2': ['grasp'], 'T3': ['grasp'], 'T8': ['grasp'],
    'T4': ['drawer'], 'T5': ['fixture', 'microwave'], 'T6': ['fixture', 'knob'],
    'T7': ['component'], 'T9': ['component'], 'T10': ['fixture'],
}


def plugin(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def required_policy():
    src = load(E/'round-01/lineage-verification.json')
    plan = load(EXPL/'registration.json')
    need(src['candidate_sha256']==POLICY_MODEL==plan['previous_specialist_model_sha256']
         and src['candidate_policy_identity']==plan['previous_specialist_policy']
         and src['all_train_only'], 'latest R3 training identity not proven')
    return plan['previous_specialist_policy']


def scope_read():
    c = load(COHORT)
    need(c['kind']=='sealed-next-recap-train-cohort-v1' and c['rollouts_complete'] is True
         and c['has_scripted_interventions'] is False and c['eligible_for_policy_evaluation'] is False
         and c['registration_sha256']==sha(EXPL/'full-registration.json')
         and c['calibration_cohort']=={t:list(SEEDS) for t in TASKS}, 'incomplete latest autonomous cohort')
    by_key = {(r['task'],r['seed']):r for r in c['episodes']}
    need(len(by_key)==len(c['episodes'])==50 and set(by_key)=={(t,s) for t in TASKS for s in SEEDS}, 'wrong latest training population')
    return by_key


def register():
    # Only at this boundary, the official rejection is independently reread; physical
    # workers below do not touch the policy benchmark or use its outcomes for actions.
    from full_behavior_collection import verify
    declared = verify()
    c = scope_read()
    pol = required_policy()
    need(declared['behavior_policy']==pol and declared['seed_population']=={t:list(SEEDS) for t in TASKS}, 'unregistered latest policy')
    from latest_pilot_audit import PILOT_REG, PILOT_AUDIT, read_audited_pilot
    pilot_sha=None
    if PILOT_REG.exists() or PILOT_AUDIT.exists():
        a=read_audited_pilot()
        need(not c['T4',4030]['original_success'] and a['parent']==c['T4',4030]['episode_dir'],
             'pre-registered pilot would not be the same original failed latest parent')
        pilot_sha=sha(PILOT_AUDIT)
    todo = [{'task':t,'seed':s,'original_success':c[t,s]['original_success'],
             'run_teacher':not c[t,s]['original_success'],'recipe':RECIPE[t],
             'use_registered_pilot':bool(pilot_sha and (t,s)==('T4',4030))}
            for t in TASKS for s in SEEDS]
    regs = dict(kind='round2-all-failed-training-parents-replay-v1', latest_cohort_sha256=sha(COHORT), pilot_replay_audit_sha256=pilot_sha,
                latest_behavior_policy=pol, source_registry={k:dict(path=str(v),sha256=sha(v)) for k,v in COLLECTORS.items()},
                adapter_sha256=sha(Path(__file__)), output_root=str(N/'repairs'),
                actions='one measured-trigger replay per failed latest TRAIN parent; never reset again or relabel',
                eval_overlap=False, registered_unix_ns=time.time_ns(), decisions=todo)
    save_new(REG,regs)
    print('ROUND2_REPLAY_REGISTERED',sum(r['run_teacher'] for r in todo),sha(REG))


def read_rules():
    r = load(REG)
    need(r['kind']=='round2-all-failed-training-parents-replay-v1' and r['eval_overlap'] is False
         and r['latest_cohort_sha256']==sha(COHORT) and r['latest_behavior_policy']==required_policy()
         and r['adapter_sha256']==sha(Path(__file__)) and r['output_root']==str(N/'repairs')
         and r['source_registry']=={k:dict(path=str(v),sha256=sha(v)) for k,v in COLLECTORS.items()}, 'latest repair registration drift')
    by_key = scope_read()
    from latest_pilot_audit import PILOT_AUDIT
    need(r['pilot_replay_audit_sha256']==(sha(PILOT_AUDIT) if PILOT_AUDIT.exists() else None),'pre-registered pilot drift')
    allkeys={(z['task'],z['seed']) for z in r['decisions']}
    need(len(r['decisions'])==len(allkeys)==50 and allkeys==set(by_key), 'repair decision population changed')
    for d in r['decisions']:
        t,s = d['task'],d['seed']
        expected=by_key[t,s]['original_success']
        need(type(expected) is bool and d['original_success'] is expected
             and d['run_teacher'] is (not expected) and d['recipe']==RECIPE[t]
             and d['use_registered_pilot'] == bool(r['pilot_replay_audit_sha256'] and (t,s)==('T4',4030)),
             'misassigned training repair')
    return r, by_key


def check_outcome(m,t,s,original_success,policy):
    h = load(E/'fixtures/eval_horizons.json')[t]
    n = m['executed_actions']
    need(m['task']==t and m['seed']==s and m['split']=='train' and m['policy']==policy
         and m['success_label_source']=='success_original' and m['fps']==15 and m['n_action_steps']==50
         and type(original_success) is bool and m['success_original'] is original_success
         and m['horizon']==h and m['terminal_observation_index']==n and m['actor_frame_indices']==[0,n]
         and m['official_steps']==n+int(original_success)
         and (0<n<h if original_success else n==h)
         and m['termination']==('success_original' if original_success else 'horizon'),
         'not a genuine latest-policy TRAIN outcome with original stop rules')


def parent_for(r, by_key, t, s, allow_success=False):
    c = by_key[t,s]
    root = Path(c['episode_dir']).resolve()
    latest = Path(load(EXPL/'registration.json')['output'])/'train'/t/f'seed-{s}'
    need(root==latest.resolve() and c['split']=='train'
         and c['behavior_policy_sha256']==r['latest_behavior_policy']['sha256']
         and sha(root/'manifest.json')==c['manifest_sha256'] and sha(root/'execution.npz')==c['execution_sha256']
         and sha(root/'terminal_observation.npz')==c['terminal_sha256'] and not (root/'error.json').exists(),
         'latest parent artifact drift')
    m = load(root/'manifest.json')
    check_outcome(m,t,s,c['original_success'],r['latest_behavior_policy'])
    need((allow_success or not c['original_success']) and m['action_source']=='autonomous_policy'
         and m['train_eligible'] is True and m['executed_actions']==c['actions'] and not root.name.endswith('.pending'),
         'latest scripted replay requires an observed failed autonomous parent')
    return root,m


def detector(module, h, ctx, task):
    fn=module.failure_evidence
    argc=len([v for v in inspect.signature(fn).parameters.values() if v.kind in (v.POSITIONAL_ONLY,v.POSITIONAL_OR_KEYWORD)])
    need(argc in (1,3), 'unsupported frozen detector arity')
    return fn(h) if argc==1 else fn(h,ctx,task)


def choose(mods,h,ctx,task):
    # Earliest certified time wins, with partial-progress teacher preferred only
    # at an exact tie. Closed/near-zero and prior-release predicates are disjoint.
    for i in range(len(mods)-1,-1,-1):
        hit=detector(mods[i],h,ctx,task)
        if hit is not None:
            return i,hit
    return None,None


def collected_plugin(t):
    return [plugin(COLLECTORS[n]) for n in RECIPE[t]]


def collect(args):
    r, c = read_rules()
    task, seed = args.task,args.seed
    need(not (r['pilot_replay_audit_sha256'] and (task,seed)==('T4',4030)), 'would duplicate the same physically audited pilot')
    parent,original = parent_for(r,c,task,seed)
    need(args.parent.resolve()==parent and args.output.resolve()==Path(r['output_root']), 'unregistered repair destination')
    mods = collected_plugin(task)
    base = mods[0]
    plans = [m.recovery_plan for m in mods]
    detectors = [m.failure_evidence for m in mods]
    base.validate_parent = lambda _: dict(original)
    # Preserve all simulation/recording functionality. Fixture alternatives use
    # the same right/left, progress, distance and 13D observation schema.
    if len(mods)>1:
        active={}
        def combined(h,ctx,t):
            for i in range(len(detectors)-1,-1,-1):
                p=detectors[i](h,ctx,t)
                if p is not None:
                    active['plan']=i
                    return p
            return None
        def plan(o,ctx):
            yield from plans[active['plan']](o,ctx)
        base.failure_evidence=combined
        base.recovery_plan=plan
    sys.argv=[str(COLLECTORS[RECIPE[task][0]]),'--parent',str(parent),'--output',str(args.output)]
    base.main()


def derive_audit(r,c,task,seed):
    root, pm = parent_for(r,c,task,seed)
    child = N/'repairs/train'/task/f'seed-{seed}'
    mf=child/'manifest.json'
    m=load(mf)
    check_outcome(m,task,seed,m['success_original'],r['latest_behavior_policy'])
    base=RECIPE[task][0]
    need(mf.stat().st_mtime_ns>=r['registered_unix_ns'] and not (child/'error.json').exists()
         and m['action_source']=='scripted_recovery' and m['collector_sha256']==r['source_registry'][base]['sha256']
         and m['parent_manifest_sha256']==sha(root/'manifest.json') and m['parent_execution_sha256']==sha(root/'execution.npz')
         and Path(m['parent']).resolve()==root and m['no_reset_after_takeover'] is True, 'unbound physical child')
    for k in ('scene_sha256','sources_sha256','joint_names','action_names','instruction','camera_keys','physics_dt','self_collision'):
        need(m[k]==pm[k], 'changed simulator or observation contract: '+k)
    mods = collected_plugin(task)
    def first(x,t,limit):
        hist=x['diagnostics']
        ctx=[json.loads(v) for v in x['fixture_context']] if 'fixture_context' in x else None
        need(hist.shape==(len(x['actions']),13) and (ctx is None or len(ctx)==len(hist)), 'missing state proof witnesses')
        for i in range(limit):
            tag,hit=choose(mods,hist[:i+1],None if ctx is None else ctx[:i+1],t)
            if tag is not None: return i,hit
        return None,None
    with np.load(child/'execution.npz',allow_pickle=False) as x, np.load(root/'execution.npz',allow_pickle=False) as y:
        out=verify_arrays(m,pm,x,y,first)
        validate_saved_dataset(child/'dataset',x['states'],x['actions'],SHAPES)
    with np.load(child/'terminal_observation.npz',allow_pickle=False) as z:
        validate_observation(z['state'],z,SHAPES)
    [physical]=read_dataset(child/'dataset')
    need(physical['numeric_sha256']==out['numeric_sha256'] and physical['instruction']==m['instruction']
         and physical['row_count']==m['executed_actions'], 'mismatched physical dataset')
    files={str(p.relative_to(child)):sha(p) for p in sorted(child.rglob('*')) if p.is_file()}
    return dict(kind='latest-trained-policy-physical-recovery-audit-v1',task=task,seed=seed,family=f'{task}:{seed}',
                child=str(child),parent=str(root),source='scripted_recovery',verified_only_for_train=True,
                original_success=m['success_original'],files_sha256=files,repair_registration_sha256=sha(REG),
                scientific_scope='latest_policy_train_no_eval',**out)


def audit(task,seed):
    r,c=read_rules()
    row=derive_audit(r,c,task,seed)
    out=N/'replay-audits'/f'{task}-{seed}.json'
    save_new(out,row)
    print('LATEST_POLICY_REPLAY_AUDITED',task,seed,row['cut'],row['original_success'],row['teacher_actions'])


def adopt_pilot():
    from latest_pilot_audit import PILOT_AUDIT, read_audited_pilot
    r,c=read_rules()
    need(r['pilot_replay_audit_sha256']==sha(PILOT_AUDIT), 'unregistered pilot')
    x=read_audited_pilot()
    par,_=parent_for(r,c,'T4',4030)
    need(x['parent']==str(par),'pilot latest failed parent identity changed')
    x['repair_registration_sha256']=sha(REG)
    x['audited_precohort_trial_sha256']=sha(PILOT_AUDIT)
    save_new(N/'replay-audits/T4-4030.json',x)
    print('LATEST_PILOT_ADOPTED_ONCE',x['original_success'],x['cut'],x['teacher_actions'])


def finalize():
    r,c=read_rules()
    records=[]; duplicate=set()
    for z in r['decisions']:
        task, seed=z['task'],z['seed']
        f=N/'replay-audits'/f'{task}-{seed}.json'
        if not z['run_teacher']:
            need(not f.exists(), 'successful autonomous latest episode must not have a teacher')
            continue
        a=load(f)
        parent,_=parent_for(r,c,task,seed)
        child=Path(a['child'])
        need(a['repair_registration_sha256']==sha(REG) and a['task']==task and a['seed']==seed
             and Path(a['parent'])==parent and child==N/'repairs/train'/task/f'seed-{seed}'
             and all(sha(child/k)==v for k,v in a['files_sha256'].items()),'latest repair drift after audit')
        if a['cut'] is None:
            need(a['original_success'] is False and a['teacher_actions']==0, 'nonintervened child not a correction')
        else:
            key=(a['family'],a['target_signature'])
            need(key not in duplicate,'duplicate actual teacher trajectory')
            duplicate.add(key)
        records.append(a)
    wins=sum(a['original_success'] and a['cut'] is not None for a in records)
    ledger=dict(kind='round2-latest-policy-training-physical-interventions-v1',records=records,
                valid_latest_behavior_rollouts=50,latest_cohort_sha256=sha(COHORT),latest_repair_registration_sha256=sha(REG),
                corrected_successes=wins, complete=True, eligible_for_specialist=(wins>0))
    save_new(N/'repair-index.json',ledger)
    print('LATEST_REPAIRS_FINALIZED',len(records),wins)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for n in ('register','finalize','verify-registration','adopt-pilot'): sub.add_parser(n)
    for n in ('collect','audit'):
        q=sub.add_parser(n); q.add_argument('--task',choices=TASKS,required=True); q.add_argument('--seed',type=int,choices=SEEDS,required=True)
        if n=='collect':
            q.add_argument('--parent',type=Path,required=True); q.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='register': register()
    elif a.command=='collect': collect(a)
    elif a.command=='audit': audit(a.task,a.seed)
    elif a.command=='verify-registration': print('VERIFIED_NEXT_REPAIR_REGISTRATION', len(read_rules()[1]), sha(REG))
    elif a.command=='adopt-pilot': adopt_pilot()
    else: finalize()


if __name__=='__main__':
    main()
