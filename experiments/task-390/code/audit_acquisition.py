"""Audit real supervision before any critic/actor: parent targets, physical rows, terminal, controller & hashes."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parents[1]
W = (E/'../../workspaces/task-387-rby1-smolvla-recap').resolve()
HIST = E.parent/'task-389-rby1-auto-recovery'
OLD = W/'human-correction-study/control'
R1 = 'c9f36607ddd84563de58dfe0936dc7513467104f7dafd097aef559543fd1d061'
HORIZONS = json.loads((E/'fixtures/eval_horizons.json').read_text())
SHAPES = dict(front=(480,640), left=(640,480), right=(640,480))
HSHA = '595624b980f0f41d4c07ff68a2a04a02de05b4505a08b77b9ff1142ccaa4f9d7'


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_policy_run(m, *, parent):
    n, success, h = m['executed_actions'], m['success_original'], HORIZONS[m['task']]
    need(type(success) is bool and m['horizon']==h and m['split']=='train' and
         m['policy']['sha256']==R1 and m['success_label_source']=='success_original'
         and m['fps']==15 and m['n_action_steps']==50 and m['terminal_observation_index']==n
         and m['actor_frame_indices']==[0,n] and m['official_steps']==n+int(success)
         and (0<n<h if success else n==h) and
         m['termination']==('success_original' if success else 'horizon'), 'episode provenance/terminal')
    if parent:
        need(m['action_source']=='autonomous_policy' and m['train_eligible'] is True, 'nonautonomous parent')


def get_module(file):
    spec=importlib.util.spec_from_file_location(file.stem,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_child(root):
    from collect_recap_rollouts import validate_observation, validate_saved_dataset
    from train_auto_recovery import validate_failure_proof
    m=load(root/'manifest.json')
    old=m['seed']<4025
    need(type(m['seed']) is int and (4025<=m['seed']<=4029 or (4020<=m['seed']<=4024 and m['task'] in ('T1','T2','T3'))),'off-cohort child')
    parent=(OLD if old else E/'autonomous')/'train'/m['task']/f"seed-{m['seed']}"
    pm=load(parent/'manifest.json')
    audit_policy_run(pm,parent=True)
    audit_policy_run(m,parent=False)
    for k in ('task','seed','horizon','scene_sha256','policy','sources_sha256','joint_names','action_names','instruction','camera_keys','physics_dt'):
        need(pm[k]==m[k],f'parent provenance field {k}')
    need(pm['success_original'] is False and m['action_source']=='scripted_recovery' and m['no_reset_after_takeover'] is True and Path(m['parent']).resolve()==parent.resolve() and
         m['parent_manifest_sha256']==sha(parent/'manifest.json') and m['parent_execution_sha256']==sha(parent/'execution.npz'),'parent was not original failed run')
    n=m['executed_actions']; cut=m['prefix_actions']; success=m['success_original']; k=n if cut is None else cut
    need((cut is None and not success) or (type(cut) is int and 0<cut<n),'invalid boundary')
    need(m['train_eligible']==bool(cut is not None and success),'incorrect teacher eligibility')
    execution=root/'execution.npz'
    with np.load(execution,allow_pickle=False) as x, np.load(parent/'execution.npz',allow_pickle=False) as q:
        states,acts,targets=x['states'],x['actions'],x['simulator_targets']
        need(states.shape==acts.shape==(n,16) and targets.shape==(n,len(m['joint_names'])) and np.isfinite(states).all()
             and np.isfinite(acts).all() and np.isfinite(targets).all(),'malformed actions')
        need(np.array_equal(acts[:k],q['actions'][:k]) and np.array_equal(targets[:k],q['simulator_targets'][:k]),'prefix applied action changed')
        upto=min(k+1,n)
        error=float(np.abs(states[:upto]-q['states'][:upto]).max())
        need(np.isfinite(error) and error<=.05 and np.isclose(error,m['max_replay_state_error'],atol=1.e-7),'policy replay observation mismatch')
        validate_saved_dataset(root/'dataset',states,acts,SHAPES)
        # Bind actual suffix, not the narrative, and make numerically identical teacher executions detectable.
        sig=sha256(targets.tobytes()+acts.tobytes()).hexdigest()
        if cut is not None:
            proof=m['failure_proof']; rule=proof['rule']
            if rule in ('closed8_hand_rise3cm_object_rise_under2cm','v2_closed15to50_empty_retreat'):
                validate_failure_proof(m,x,cut)
            else:
                files={'iter_repair_empty_grasp_retreat_v1':'grasp','iter_fixture_stalled_retreat_v1':'fixture','iter_partial_component_stall_v1':'partial'}
                kind=files[rule]; file=E/'code'/f'repair_round01_{kind}.py'
                if m.get('collector_kind')=='iter_recap_ketchup_residual_v1':
                    need(kind=='grasp' and m['task']=='T3' and m['seed']==4022, 'unregistered residual family')
                    file=E/'code/repair_round01_ketchup_residual.py'
                    need(sha(E/'round-01/residual-training-addendum.json')=='2f8d0ea213a26a68896e2d3316526c3404c32f12ebe4bc6f4c0ce113c6d0724c', 'unregistered residual trial')
                need(sha(file)==m['collector_sha256'],'different teacher code')
                detect=get_module(file).failure_evidence
                h=x['diagnostics']; need(h.shape==(n,13) and np.isfinite(h).all(),'invalid detector inputs')
                ctx=None if kind=='grasp' else [json.loads(v) for v in x['fixture_context'][:cut+1]]
                def trigger(at):
                    return detect(h[:at+1]) if ctx is None else detect(h[:at+1],ctx[:at+1],m['task'])
                need(trigger(cut)==proof and all(trigger(t) is None for t in range(cut)),'not first measured trigger')
                need(np.array_equal(x['controller'],np.r_[np.zeros(cut),np.ones(n-cut)])
                     and m['source_controller_segments']==[{'start':0,'stop':cut,'owner':'autonomous_policy'},
                     {'start':cut,'stop':n,'owner':'scripted_recovery'}],'controller receipts')
            need(not np.array_equal(targets[k:],q['simulator_targets'][k:n]),'scripted suffix did not alter actual targets')
    with np.load(root/'terminal_observation.npz',allow_pickle=False) as term:
        validate_observation(term['state'],term,SHAPES)
    files={str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file()}
    return dict(path=str(root),parent=str(parent),task=m['task'],seed=m['seed'],parent_success=False,
                success_original=success,cut=cut,actions=n,teacher_actions=n-k,max_prefix_state_error=error,
                numeric_action_signature=sig,prefix_unchanged=True,all_files_sha256=files,
                evidence='historical' if HIST in root.parents else 'new')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--snapshot',action='store_true',help='Audit only available finalized children, never a training gate')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    need(not args.output.exists(),'fresh audit output required')
    doc=load(HIST/'training-inputs.json')
    need(sha(HIST/'training-inputs.json')==HSHA,'historical branch index changed')
    accepted={r['path']:r for r in doc['accepted_records']}
    old_dirs=[p.parent for p in sorted((HIST/'attempts').glob('v*/train/*/seed-*/manifest.json'))]
    new_dirs=[p.parent for p in sorted((E/'repairs').glob('*/train/*/seed-*/manifest.json')) if not p.parent.name.endswith('.pending')]
    need(len(old_dirs)==13 and len(accepted)==9,'historical branch count')
    res=[]; seen=set()
    for d in old_dirs+new_dirs:
        row=audit_child(d); res.append(row)
        if row['success_original'] and HIST in d.parents:
            need(str(d) in accepted and accepted[str(d)]['all_files_sha256']==row['all_files_sha256'],'historical files drift')
        if row['cut'] is not None:
            key=(row['task'],row['seed'],row['numeric_action_signature'])
            need(key not in seen,'duplicate intervened trajectory'); seen.add(key)
    completed=[]; expected_children=set()
    for t in HORIZONS:
        for s in range(4025,4030):
            d=E/'autonomous'/'train'/t/f'seed-{s}'
            if not (d/'manifest.json').is_file():
                if args.snapshot: continue
                raise ValueError(f'missing new parent {t}/{s}')
            m=load(d/'manifest.json'); audit_policy_run(m,parent=True)
            need(m['seed']==s and m['task']==t,'family')
            if not m['success_original']: expected_children.add((t,s))
            completed.append({'task':t,'seed':s,'success_original':m['success_original'],'actions':m['executed_actions'],
                              'path':str(d),'manifest_sha256':sha(d/'manifest.json'),'execution_sha256':sha(d/'execution.npz')})
    if not args.snapshot:
        addendum=E/'round-01/residual-training-addendum.json'
        if addendum.exists():
            if not (E/'repairs/ketchup-residual-v1/train/T3/seed-4022/manifest.json').is_file():
                from quarantine_residual import audit as audit_quarantine
                need(load(E/'round-01/residual-quarantine.json')==audit_quarantine(),'unaccounted preregistered supplemental trial')
        actual=[(r['task'],r['seed']) for r in res if r['evidence']=='new' and r['seed']>=4025]
        need(len(actual)==len(set(actual)) and set(actual)==expected_children,'missing repair decisions or intervention on success')
        need(len(completed)==50 and {(r['task'],r['seed']) for r in res if r['evidence']=='new' and r['seed']<4025}=={('T3',4020),('T3',4022)},'incomplete special cohort')
    pos=[r for r in res if r['cut'] is not None and r['success_original']]
    neg=[r for r in res if r['cut'] is not None and not r['success_original']]
    counts=Counter((r['evidence'],r['success_original']) for r in res if r['cut'] is not None)
    need(counts['historical',True]==9 and sum(r['teacher_actions'] for r in pos if r['evidence']=='historical')==2713,'previous training ledger mismatch')
    out=dict(schema_version=1,complete=not args.snapshot,protocol_sha256=sha(E/'protocol.json'),audit_code_sha256=sha(Path(__file__)),
             accepted=[r['path'] for r in pos],failed_interventions=[r['path'] for r in neg],no_takeover=[r['path'] for r in res if r['cut'] is None],
             fresh_verified_repairs=counts['new',True],accepted_teacher_actions=sum(r['teacher_actions'] for r in pos),records=res,new_parents=completed)
    q=E/'round-01/residual-quarantine.json'
    if q.exists():
        out['technical_exclusions']=[{'path':str(q),'sha256':sha(q),'actor':False,'value':False,'why':'unsealed supplemental trial'}]
    tmp=args.output.with_suffix('.pending'); tmp.write_text(json.dumps(out,indent=2)+'\n'); tmp.rename(args.output)
    print('AUDITED',len(res),'attempts',len(pos),'verified successful branches',counts['new',True],'fresh;',len(neg),'failed real interventions;',len(completed),'new parents')


if __name__=='__main__':
    main()
