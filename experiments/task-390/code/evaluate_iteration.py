"""Fail-closed evaluator gate for an iteration (never chooses on confirmation data).

Workflow: predeclare -> plan -> execute-task (or external equivalent) -> verify screen
-> nominate -> execute-task confirmation -> verify confirm.  Only a passed confirmation
can be used to execute public.  This program never starts a simulator unless the
explicit execute-task command is used with a stage runner.
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np

TASKS=[f"T{i}" for i in range(1,11)]
ROOT=Path(__file__).resolve().parents[1]

def die(s): raise ValueError(s)
def load(p): return json.loads(Path(p).read_text())
def dump(p, x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists(): die(f"refuse overwrite: {p}")
    p.write_text(json.dumps(x,indent=2,sort_keys=True)+"\n")
def sha_file(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def sha_tree(p):
    p=Path(p).resolve(); rows=[]
    for f in sorted(x for x in p.rglob('*') if x.is_file()):
        rows.append((str(f.relative_to(p)),sha_file(f)))
    if not rows: die(f"empty policy: {p}")
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest(),rows
def policy(path):
    p=Path(path).resolve(); m=p/'model.safetensors'
    if not m.is_file(): die(f"missing model: {m}")
    tree,files=sha_tree(p)
    return {'path':str(p),'model_sha256':sha_file(m),'tree_sha256':tree,'files':files}
def seeds(d):
    out={}
    for t in TASKS:
        x=load(Path(d)/f'{t}.json'); v=x.get('seeds')
        if x.get('task')!=t or not isinstance(v,list) or len(v)!=len(set(v)) or not all(isinstance(i,int) for i in v): die(f'bad seeds {t}')
        out[t]=v
    return out
def current_hashes():
    return {'protocol_sha256':sha_file(ROOT/'protocol.json'), 'horizons_sha256':sha_file(ROOT/'fixtures/eval_horizons.json'),
            'screen_seed_sha256':sha_tree(ROOT/'seeds/screen')[0], 'confirm_seed_sha256':sha_tree(ROOT/'seeds/confirm')[0]}
def rounddir(x):
    p=ROOT/x
    if p.parent!=ROOT or not x.startswith('round-'): die('round must be a direct round-* directory')
    return p
def assert_clean_before_screen(d):
    for n in ('screen','confirm','public','nomination.json'):
        if (d/n).exists(): die(f'cannot predeclare after evaluation material exists: {d/n}')
def predeclare(d):
    d.mkdir(exist_ok=True); assert_clean_before_screen(d)
    h=load(ROOT/'fixtures/eval_horizons.json'); sc=seeds(ROOT/'seeds/screen'); co=seeds(ROOT/'seeds/confirm')
    if any(len(sc[t])!=4 for t in TASKS) or any(len(co[t])!=20 for t in TASKS): die('registered cohort sizes changed')
    # screen is selection-only: clear deterministic criterion, no CI/public claim.
    doc={'kind':'recap-screen-selection-addendum-v1','created_unix_ns':time.time_ns(), **current_hashes(),
         'screen_criterion':'candidate total successes strictly exceeds R1 and is not lower than B0 over identical 40 registered screen episodes',
         'screen_is_not_confirmation':True,'candidate_rule':'only the single frozen candidate named in plan.json may be nominated; no retuning/replacement after screen',
         'confirmation_rule':'registered 200 seeds per policy are inaccessible to screen and required for promotion','tasks':TASKS,
         'screen_seeds':sc,'confirmation_seeds':co,'horizons':h}
    dump(d/'screen-selection-addendum.json',doc); print('PREDECLARED',d); return doc
def ensure_predeclared(d):
    x=load(d/'screen-selection-addendum.json')
    if {k:x[k] for k in current_hashes()} != current_hashes(): die('protocol/fixtures/seeds changed after declaration')
    return x
def plan(d,candidate,r1,b0,public_seeds):
    ensure_predeclared(d)
    public_seeds=Path(public_seeds)
    if any(len(seeds(public_seeds)[t]) < 50 for t in TASKS): die('official public seed fixture has fewer than 50 seeds')
    if (d/'screen').exists() or (d/'confirm').exists(): die('plan must precede screen')
    doc={'kind':'recap-evaluation-plan-v1','created_unix_ns':time.time_ns(),**current_hashes(),
         'policies':{'candidate':policy(candidate),'R1':policy(r1),'B0':policy(b0)},
         'screen':{'seeds_dir':str((ROOT/'seeds/screen').resolve()),'episodes_per_task':4,'tasks':TASKS},
         'confirm':{'seeds_dir':str((ROOT/'seeds/confirm').resolve()),'episodes_per_task':20,'tasks':TASKS},
         'public':{'seeds_dir':str(Path(public_seeds).resolve()),'episodes_per_task':50,'tasks':TASKS,'prohibited_before_confirmation':True}}
    dump(d/'plan.json',doc); print('PLANNED',d); return doc
def getplan(d):
    ensure_predeclared(d); x=load(d/'plan.json')
    if {k:x[k] for k in current_hashes()} != current_hashes(): die('plan fixture drift')
    for n in ('candidate','R1','B0'):
        got=policy(x['policies'][n]['path'])
        if got['tree_sha256']!=x['policies'][n]['tree_sha256']: die(f'policy drift: {n}')
    return x
def phase_spec(plan, phase):
    if phase not in ('screen','confirm','public'): die('bad phase')
    return plan[phase]
def audit_task(folder,t,expected_seeds,expected_policy,horizon, receipt_required=True):
    folder=Path(folder); s=load(folder/'summary.json'); rows=load(folder/'episodes.json')
    if not (s.get('task')==t and s.get('episodes')==len(expected_seeds)==len(rows) and s.get('horizon_steps')==horizon and [r.get('seed') for r in rows]==expected_seeds and s.get('successes')==sum(r.get('success') is True for r in rows)): die(f'invalid summary {folder}')
    if Path(s.get('policy_path','')).resolve()!=Path(expected_policy['path']).resolve(): die(f'policy path mismatch {folder}')
    for r in rows:
        if r.get('task')!=t or type(r.get('success')) is not bool or not isinstance(r.get('steps'),int) or not (1<=r['steps']<=horizon) or (not r['success'] and r['steps']!=horizon): die(f'invalid row {folder}')
        f=folder/f"episode_seed{r['seed']}.npz"
        with np.load(f,allow_pickle=False) as z:
            if bool(z['success'].item())!=r['success'] or z['actions'].shape!=(r['steps']-int(r['success']),16) or not np.isfinite(z['actions']).all(): die(f'bad trace {f}')
    rp=folder/'receipt.json'
    if receipt_required:
        if not rp.is_file(): die(f'missing receipt {rp}')
        z=load(rp)
        if z.get('policy')!=expected_policy or z.get('task')!=t or z.get('seeds')!=expected_seeds or z.get('horizon')!=horizon or z.get('completed') is not True: die(f'bad receipt {rp}')
    return sum(r['success'] for r in rows)
def audit_phase(d,phase, receipt_required=True):
    p=getplan(d); spec=phase_spec(p,phase); hs=load(ROOT/'fixtures/eval_horizons.json')
    if phase=='public' and not (d/'confirmation-pass.json').is_file(): die('public requires confirmation pass')
    totals={}
    for name, pol in p['policies'].items():
        if phase=='public' and name!='candidate': continue
        total=0
        for t in TASKS: total+=audit_task(d/phase/name/t,t,seeds(spec['seeds_dir'])[t] if spec['seeds_dir'] else list(range(100000,100050)),pol,hs[t],receipt_required)
        totals[name]=total
    return totals
def verify_screen(d):
    totals=audit_phase(d,'screen')
    doc={'kind':'recap-screen-report-v1','totals':totals,'candidate_minus_R1':totals['candidate']-totals['R1'],'candidate_minus_B0':totals['candidate']-totals['B0'],
         'criterion_passed':totals['candidate']>totals['R1'] and totals['candidate']>=totals['B0'],'selection_only':True}
    dump(d/'screen-report.json',doc); print(json.dumps(doc)); return doc
def nominate(d):
    if (d/'nomination.json').exists(): die('nomination already immutable')
    s=load(d/'screen-report.json')
    if not s.get('criterion_passed'): die('screen criterion failed; no confirmation permitted')
    p=getplan(d); c=p['policies']['candidate']
    doc={'kind':'recap-frozen-nomination-v1','created_unix_ns':time.time_ns(),'frozen_before_confirmation':True,**current_hashes(),
         'candidate_sha256':c['model_sha256'],'candidate_tree_sha256':c['tree_sha256'],'R1_sha256':p['policies']['R1']['model_sha256'],'B0_sha256':p['policies']['B0']['model_sha256'],
         'confirmation_seeds':seeds(ROOT/'seeds/confirm')['T1'],'all_confirmation_seeds':seeds(ROOT/'seeds/confirm'),'screen_report_sha256':sha_file(d/'screen-report.json')}
    # legacy verifier expects a flat 20 list and separate hashes; all tasks use same registered cohort.
    dump(d/'nomination.json',doc); print('NOMINATED',c['model_sha256']); return doc
def verify_confirm(d):
    n=load(d/'nomination.json'); p=getplan(d)
    if not n.get('frozen_before_confirmation') or n.get('candidate_sha256')!=p['policies']['candidate']['model_sha256']: die('candidate not frozen')
    totals=audit_phase(d,'confirm'); doc={'kind':'recap-confirmation-report-v1','totals':totals,
       'candidate_minus_R1':totals['candidate']-totals['R1'],'candidate_minus_B0':totals['candidate']-totals['B0'],
       'note':'promotion statistics are authoritatively computed by preregistered verify_promotion.py; this report does not promote'}
    dump(d/'confirmation-report.json',doc); print(json.dumps(doc)); return doc
def task_command(d,phase,name,t, runner=None, execute=False, workdir=None):
    p=getplan(d); spec=phase_spec(p,phase)
    if phase=='confirm' and not (d/'nomination.json').is_file(): die('confirmation requires immutable nomination')
    if phase=='public' and not (d/'confirmation-pass.json').is_file(): die('public requires confirmation pass')
    if name not in p['policies'] or (phase=='public' and name!='candidate'): die('bad policy for phase')
    ss=seeds(spec['seeds_dir'])[t] if spec['seeds_dir'] else list(range(100000,100050)); h=load(ROOT/'fixtures/eval_horizons.json')[t]
    out=d/phase/name/t
    if out.exists(): die(f'refuse existing/partial output {out}')
    cmd=['./run_python.sh','vla_lab/scripts/eval_smolvla.py','--task',t,'--seeds-dir',spec['seeds_dir'],'--episodes',str(len(ss)),'--policy-path',p['policies'][name]['path'],'--output',str(d/phase/name),'--no-video','--device','cuda:0']
    receipt={'kind':'recap-eval-task-receipt-v1','created_unix_ns':time.time_ns(),'phase':phase,'policy':p['policies'][name],'task':t,'seeds':ss,'horizon':h,'command':cmd,'completed':False}
    if not execute:
        print(json.dumps({'label':f'eval-{d.name}-{phase}-{name}-{t}','kind':'sim','command':cmd,'receipt':receipt},indent=2)); return
    if not runner: die('--execute requires --runner')
    out.mkdir(parents=True); dump(out/'receipt.json',receipt)
    label=f'eval-{d.name}-{phase}-{name}-{t}'
    z=subprocess.run([runner,label,'sim',*cmd],cwd=str(Path(workdir).resolve()) if workdir else None)
    r=load(out/'receipt.json'); r['completed']=z.returncode==0; r['completed_unix_ns']=time.time_ns(); (out/'receipt.json').write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    if z.returncode: raise SystemExit(z.returncode)
def main():
    a=argparse.ArgumentParser(); sub=a.add_subparsers(dest='cmd',required=True)
    for x in ('predeclare','plan','verify-screen','nominate','verify-confirm'):
        q=sub.add_parser(x); q.add_argument('--round',required=True)
    q=sub.choices['plan']; q.add_argument('--candidate',required=True);q.add_argument('--r1',required=True);q.add_argument('--b0',required=True);q.add_argument('--public-seeds',required=True)
    q=sub.add_parser('audit-existing');q.add_argument('--folder',required=True);q.add_argument('--task',required=True,choices=TASKS);q.add_argument('--seeds',required=True);q.add_argument('--policy',required=True);q.add_argument('--horizon',required=True,type=int)
    q=sub.add_parser('task');q.add_argument('--round',required=True);q.add_argument('--phase',required=True,choices=('screen','confirm','public'));q.add_argument('--policy',required=True,choices=('candidate','R1','B0'));q.add_argument('--task',required=True,choices=TASKS);q.add_argument('--execute',action='store_true');q.add_argument('--runner');q.add_argument('--workdir',type=Path)
    z=a.parse_args(); d=rounddir(getattr(z,'round','round-audit')) if z.cmd!='audit-existing' else None
    if z.cmd=='predeclare':predeclare(d)
    elif z.cmd=='plan':plan(d,z.candidate,z.r1,z.b0,z.public_seeds)
    elif z.cmd=='verify-screen':verify_screen(d)
    elif z.cmd=='nominate':nominate(d)
    elif z.cmd=='verify-confirm':verify_confirm(d)
    elif z.cmd=='audit-existing':
        seed_doc=load(Path(z.seeds)/f'{z.task}.json')
        if seed_doc.get('task')!=z.task or not isinstance(seed_doc.get('seeds'),list): die('invalid selected seed fixture')
        print('AUDIT_SUCCESS',audit_task(z.folder,z.task,seed_doc['seeds'],policy(z.policy),z.horizon,False))
    else:task_command(d,z.phase,z.policy,z.task,z.runner,z.execute,z.workdir)
if __name__=='__main__':
    try: main()
    except (ValueError,OSError,KeyError,json.JSONDecodeError) as e: print('NOT_VERIFIED:',e,file=sys.stderr); raise SystemExit(2)
