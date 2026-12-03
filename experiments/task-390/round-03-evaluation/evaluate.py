"""Prospective immutable Round03 evaluation. No execution without explicit run/task."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
TRAIN = E / 'round-03-training'
W = E.parents[1] / 'workspaces/task-387-rby1-smolvla-recap'
P = W / 'lightwheel_rby1_transfer'
sys.path[:0] = [str(E/'code'), str(TRAIN)]
import evaluate_iteration as physical

TASKS = tuple(f'T{i}' for i in range(1,11))
ARMS = ('candidate','R1','B0')
DEV = tuple(range(9370,9374))
CONFIRM = tuple(range(9520,9540))
PUBLIC = tuple(range(100000,100050))
HORIZONS = E/'fixtures/eval_horizons.json'
RUNNER = E/'runstage.bash'
CANDIDATE = TRAIN/'actor-train-ready/deploy/pretrained_model'
ACTOR_AUDIT = TRAIN/'actor-train-audit.json'
BASELINES = {
    'R1': (W/'runs/recap-pair/R1/deploy/pretrained_model',
           '6f89f295859bc3be80208590dad78fe8a7a1e24c12df273bd75b032aca81e5dc',
           '2db1fd952f1648bb191c85e3a453442df14d389aee15c249d48d7a883f6ab23d'),
    'B0': (W/'runs/B0-oracle-25000/checkpoints/025000/pretrained_model',
           '8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3',
           '9ca275c71da2e7225b3f899405715b428632d540c8370fc144a9b456333283d5'),
}
CONTROL = dict(fps=15, chunk_size=50, n_action_steps=50, success_rule='success_original', no_video=True)
RULE = dict(candidate_vs_R1_pp_min=5., candidate_vs_R1_paired_lower_pp_gt=0.,
            candidate_vs_B0_pp_min=0., candidate_vs_B0_paired_lower_pp_gt=-5.,
            bootstrap_replicates=10000, bootstrap_seed=1000)
PLAN = HERE/'plan.json'
REG = HERE/'evaluation-contract.json'


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')


def same_or_write(path, value):
    if path.exists():
        need(load(path)==value,'immutable result differs: '+str(path))
    else:
        write(path,value)


def normalize(value):
    return json.loads(json.dumps(value))


def seed_values(value, seeded=False):
    if isinstance(value,dict):
        for key,node in value.items():
            yield from seed_values(node,seeded or 'seed' in key.lower())
    elif isinstance(value,list):
        for node in value:
            yield from seed_values(node,seeded)
    elif type(value) is int and seeded:
        yield value


def seed_custody():
    """Only declarations/fixtures, not official per-case outcomes; nested seed maps count."""
    roots=[E]+[d for d in E.parent.iterdir() if d.is_dir() and d!=E
                  and d.name.lower().startswith(('task-387','task-388','task-389'))]
    declarations={}
    proposed=set(DEV)|set(CONFIRM)
    need(not set(DEV)&set(CONFIRM) and len(DEV)==4 and len(CONFIRM)==20
         and all(9000<=s<10000 for s in proposed),'fixed fresh isolated evaluation seeds')
    for root in roots:
        for directory,dirs,files in os.walk(root):
            folder=Path(directory)
            dirs[:]=[d for d in dirs if folder/d!=HERE and d not in
                     ('development','confirmation','public','screen','confirm','__pycache__')]
            for name in files:
                if not name.endswith('.json'):
                    continue
                fixture=folder.name.endswith('seeds') and re.fullmatch(r'T(?:[1-9]|10)\.json',name)
                declared=re.search(r'(^|[-_])(registration|prereg|preregistration|plan|protocol|contract)([-_.]|$)',name)
                if not(fixture or declared):
                    continue
                file=folder/name
                need(not (proposed&set(seed_values(load(file)))),'previously reserved evaluation seeds: '+str(file))
                declarations[str(file.resolve())]=sha(file)
    need(str(E/'next-round/preregistration.json') in declarations,'Round02 custody not checked')
    need(str(E/'round-01/plan.json') in declarations,'Round01 custody not checked')
    return declarations


def canonical_sources():
    paths=[Path(__file__), HERE/'audit_completion.py', HERE/'test_evaluate.py', HERE/'run.bash', HERE/'audit.bash',
           RUNNER, HORIZONS, E/'code/evaluate_iteration.py', E/'code/verify_promotion.py',
           TRAIN/'run_actor.py', TRAIN/'verify_actor_stage.py']
    seals=[(E/'registration.sha256',E),(E/'code/training-seal.sha256',E/'code'),
           (W/'score-recovery-20261126/checkout/evaluation-fixtures.sha256',P),
           (W/'score-recovery-20261126/checkout/scene-fixtures.sha256',P),
           (W/'delivery-final/R1-DEPLOY.sha256',BASELINES['R1'][0])]
    for seal,base in seals:
        paths.append(seal)
        for line in seal.read_text().splitlines():
            expected,name=line.split(maxsplit=1)
            source=(base/name.removeprefix('*')).resolve()
            need(sha(source)==expected,'original source seal drift: '+str(source))
            paths.append(source)
    need(physical.seeds(P/'vla_lab/eval_seeds')=={t:list(PUBLIC) for t in TASKS},'canonical public fixtures changed')
    h=load(HORIZONS)
    need(set(h)==set(TASKS) and all(type(v)is int and v>0 for v in h.values()),'invalid frozen horizon')
    for task in TASKS:
        paths.append(P/'vla_lab/eval_seeds'/f'{task}.json')
    return {str(p.resolve()):sha(p) for p in sorted(set(paths))}


def actor_lineage():
    """Reproduce full source/cache/value and optimizer provenance, never trust one flag."""
    need(ACTOR_AUDIT.is_file(),'no complete actual Round03 actor audit')
    import run_actor as actor
    import verify_actor_stage as verifier
    refs,corpus,cache=actor.inputs()
    contract=load(actor.REG)
    need(contract==dict(refs,created_ns=contract['created_ns']),'actor contract changed')
    verifier.smoke_ready()
    actual=verifier.material('train')
    need(actual==load(ACTOR_AUDIT) and actual['verified'] is True and actual['sources_current'] is True
         and actual['role']=='train' and actual['eligible_for_prospective_policy_evaluation'] is True
         and actual['optimizer_main_draws']==24000 and actual['auxiliary_draws']==3000
         and actual['latest_correction_draws']>0 and actual['model_path']==str(CANDIDATE),
         'actual main/auxiliary model lineage incomplete')
    from build_corpus import sealed_parent_receipts,sealed_repair_records
    cohort,_,parents=sealed_parent_receipts()
    index,repairs=sealed_repair_records(cohort,parents)
    need(corpus['cohort_sha256']==sha(cohort) and corpus['children_sha256']==sha(index)
         and len(parents)==50 and sum(r['actor_positive_eligible'] for r in repairs)>0,
         'physical latest outcomes or corrections changed')
    pol=normalize(physical.policy(CANDIDATE))
    need(pol['model_sha256']==actual['model_sha256'],'evaluated candidate differs from actual learned model')
    return dict(actor_audit_sha256=sha(ACTOR_AUDIT), actor_contract_sha256=sha(actor.REG),
                corpus_sha256=sha(actor.CORPUS), value_selection_sha256=sha(actor.SELECTION),
                cache_index_sha256=sha(cache['root']/'cache-index.json'), smoke_sha256=sha(actor.SMOKE),
                source=actual, policy=pol, latest_train_parents=50,
                actual_new_recovery_successes=sum(r['actor_positive_eligible'] for r in repairs))


def baseline_policies():
    result={}
    for name,(path,model,tree) in BASELINES.items():
        pol=normalize(physical.policy(path))
        need(pol['model_sha256']==model and pol['tree_sha256']==tree,'original baseline drift: '+name)
        result[name]=pol
    return result


def seed_spec(phase):
    need(phase in ('development','confirmation','public'),'unknown evaluation phase')
    values={'development':DEV,'confirmation':CONFIRM,'public':PUBLIC}[phase]
    root=P/'vla_lab/eval_seeds' if phase=='public' else HERE/(phase+'-seeds')
    return dict(seed_dir=str(root), seeds={t:list(values) for t in TASKS}, episodes_per_task=len(values))


def check():
    lineage=actor_lineage()
    return dict(lineage=lineage,policies=dict(candidate=lineage['policy'],**baseline_policies()),
                sources=canonical_sources(), custody=seed_custody())


def predeclare():
    need(not any((HERE/n).exists() for n in ('plan.json','evaluation-contract.json','development','confirmation','public',
        'completion.json','development-seeds','confirmation-seeds')),'refuse existing/partial evaluation declaration')
    x=check()
    for phase in ('development','confirmation'):
        for task,seeds in seed_spec(phase)['seeds'].items():
            write(HERE/(phase+'-seeds')/(task+'.json'),dict(task=task,seeds=seeds,kind='round03-fixed-evaluation-seeds-v1'))
    reg=dict(kind='round03-fixed-evaluation-contract-v1',created_unix_ns=time.time_ns(),
             control=CONTROL,confirmation_rule=RULE,tasks=list(TASKS),
             phases={phase:seed_spec(phase) for phase in ('development','confirmation','public')},
             lineage=x['lineage'],policies=x['policies'],sources=x['sources'],prior_seed_declarations=x['custody'],
             no_adaptive_checkpoint_or_seed_selection=True,public_last_only=True)
    write(REG,reg)
    write(PLAN,dict(kind='round03-fixed-evaluation-plan-v1',contract_sha256=sha(REG),
                   policies=x['policies'],lineage_sha256=sha(ACTOR_AUDIT),phases=reg['phases']))
    return reg


def plan():
    reg,p=load(REG),load(PLAN)
    need(reg['kind']=='round03-fixed-evaluation-contract-v1' and p['kind']=='round03-fixed-evaluation-plan-v1'
         and p['contract_sha256']==sha(REG) and reg['control']==CONTROL and reg['confirmation_rule']==RULE
         and reg['tasks']==list(TASKS) and reg['no_adaptive_checkpoint_or_seed_selection'] is True
         and reg['public_last_only'] is True,'evaluation contract drift')
    need(ACTOR_AUDIT.stat().st_mtime_ns <= reg['created_unix_ns'], 'evaluation predates complete actor audit')
    need(reg['sources']==canonical_sources(),'frozen executable/scene/camera/control source drift')
    fresh=seed_custody()
    need(all(fresh.get(path)==digest for path,digest in reg['prior_seed_declarations'].items()),'historical seed declaration drift')
    lin=actor_lineage()
    need(lin==reg['lineage'] and p['lineage_sha256']==sha(ACTOR_AUDIT),'learning/data lineage changed')
    pol=dict(candidate=lin['policy'],**baseline_policies())
    need(reg['policies']==p['policies']==pol,'checkpoint drift')
    spec={phase:seed_spec(phase) for phase in ('development','confirmation','public')}
    need(reg['phases']==p['phases']==spec,'fixed evaluation population drift')
    for phase in ('development','confirmation'):
        for t,ids in spec[phase]['seeds'].items():
            need(load(Path(spec[phase]['seed_dir'])/(t+'.json'))==dict(task=t,seeds=ids,kind='round03-fixed-evaluation-seeds-v1'),
                 'seed fixture drift')
    return reg,p


def label(phase,arm,task):
    return f'eval-round3-{phase}-{arm}-{task}'


def command(phase,arm,task,reg,p):
    need(phase in reg['phases'] and arm in ARMS and task in TASKS and (phase!='public' or arm=='candidate'),
         'invalid phase/policy/task')
    spec=reg['phases'][phase]
    return ['./run_python.sh','vla_lab/scripts/eval_smolvla.py','--task',task,'--seeds-dir',spec['seed_dir'],
            '--episodes',str(spec['episodes_per_task']),'--policy-path',p['policies'][arm]['path'],
            '--output',str(HERE/phase/arm),'--horizons',str(HORIZONS),'--n-action-steps','50','--no-video','--device','cuda:0']


def artifacts(folder):
    rows=[(str(f.relative_to(folder)),sha(f)) for f in sorted(folder.rglob('*')) if f.is_file() and f.name!='receipt.json']
    need(rows,'empty simulator artifact tree')
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def audit_task(phase,arm,task,reg,p):
    folder=HERE/phase/arm/task
    row=load(folder/'receipt.json')
    spec=reg['phases'][phase]
    expected_command=command(phase,arm,task,reg,p)
    need(row['kind']=='round03-evaluation-task-v1' and row['completed'] is True and row['phase']==phase
         and row['arm']==arm and row['task']==task and row['seeds']==spec['seeds'][task]
         and row['policy']==p['policies'][arm] and row['horizon']==load(HORIZONS)[task]
         and row['control']==CONTROL and row['command']==expected_command and row['contract_sha256']==sha(REG),
         'incomplete or misbound physical evaluation')
    total=physical.audit_task(folder,task,spec['seeds'][task],p['policies'][arm],row['horizon'],receipt_required=False)
    need(row['artifact_tree_sha256']==artifacts(folder) and row['episodes_sha256']==sha(folder/'episodes.json')
         and row['summary_sha256']==sha(folder/'summary.json'),'evaluation outputs changed')
    prefix=E/'logs'/label(phase,arm,task)
    mp,cp=Path(str(prefix)+'-usage.json'),Path(str(prefix)+'-command.txt')
    need(row['meter']==dict(path=str(mp),sha256=sha(mp),command_path=str(cp),command_sha256=sha(cp)),
         'meter receipt binding changed')
    meter=load(mp)
    start=int(datetime.fromisoformat(meter['started']).timestamp()*1e9)
    need(meter['command']==expected_command and shlex.split(cp.read_text())==['sim']+expected_command
         and meter['exit_code']==0 and meter['error'] is None and meter['samples']>0
         and 0<meter['device_peak_mib']<=15000
         and reg['created_unix_ns']<=row['created_unix_ns']<=start<=mp.stat().st_mtime_ns<=row['completed_unix_ns'],
         'not a fresh exact metered physical command')
    for gate in phase_prerequisites(phase):
        need(gate.stat().st_mtime_ns<=row['created_unix_ns'],'downstream trial predates passing upstream gate')
    return total


def phase_prerequisites(phase):
    if phase=='development':
        return []
    if phase=='confirmation':
        return [HERE/'development-report.json',HERE/'development-pass.json']
    return [HERE/'development-pass.json',HERE/'confirmation-report.json',HERE/'public-ready.json']


def launch(phase,arm,task):
    reg,p=plan()
    if phase=='confirmation':
        need(audit_development(reg,p)['criterion_passed'],'development does not pass')
        need(load(HERE/'development-pass.json')==development_pass(),'no actual sealed nomination')
    if phase=='public':
        need(arm=='candidate' and audit_confirmation(reg,p)['passed'],'confirmation does not pass')
        need(load(HERE/'public-ready.json')==public_ready(),'no actual sealed public gate')
    cmd=command(phase,arm,task,reg,p)
    folder=HERE/phase/arm/task
    prefix=E/'logs'/label(phase,arm,task)
    need(not folder.exists() and not list(prefix.parent.glob(prefix.name+'*')),'refuse prior/partial metered trial')
    row=dict(kind='round03-evaluation-task-v1',created_unix_ns=time.time_ns(),completed=False,
             phase=phase,arm=arm,task=task,seeds=reg['phases'][phase]['seeds'][task],policy=p['policies'][arm],
             horizon=load(HORIZONS)[task],control=CONTROL,command=cmd,contract_sha256=sha(REG))
    write(folder/'receipt.json',row)
    subprocess.run([str(RUNNER),label(phase,arm,task),'sim',*cmd],cwd=P,check=True)
    physical.audit_task(folder,task,row['seeds'],row['policy'],row['horizon'],receipt_required=False)
    mp,cp=Path(str(prefix)+'-usage.json'),Path(str(prefix)+'-command.txt')
    row.update(completed=True,completed_unix_ns=time.time_ns(),artifact_tree_sha256=artifacts(folder),
               episodes_sha256=sha(folder/'episodes.json'),summary_sha256=sha(folder/'summary.json'),
               meter=dict(path=str(mp),sha256=sha(mp),command_path=str(cp),command_sha256=sha(cp)))
    # Replace only this initially reserved incomplete receipt; no physical data overwrite.
    (folder/'receipt.json').write_text(json.dumps(row,indent=2,sort_keys=True)+'\n')
    audit_task(phase,arm,task,reg,p)
    return row


def scores(phase,arm,reg,p):
    total=0
    matrix=[]
    for task in TASKS:
        total+=audit_task(phase,arm,task,reg,p)
        matrix.append([r['success'] for r in load(HERE/phase/arm/task/'episodes.json')])
    a=np.asarray(matrix,dtype=float)
    need(a.shape==(10,reg['phases'][phase]['episodes_per_task']) and int(a.sum())==total,'incomplete outcome matrix')
    return a,total


def paired(candidate,baseline):
    need(candidate.shape==baseline.shape==(10,20) and np.isin(candidate,[0,1]).all() and np.isin(baseline,[0,1]).all(),
         'need 200 paired binary confirmation outcomes')
    diff=candidate-baseline
    rng=np.random.default_rng(1000)
    samples=np.array([diff[np.arange(10)[:,None],rng.integers(20,size=diff.shape)].mean() for _ in range(10000)])
    return [100*float(diff.mean()),100*float(np.quantile(samples,.025))]


def threshold(r1,b0):
    return r1[0]>=4.999999 and r1[1]>0 and b0[0]>=0 and b0[1]>-5


def audit_development(reg,p):
    totals={arm:scores('development',arm,reg,p)[1] for arm in ARMS}
    return dict(kind='round03-development-report-v1',plan_sha256=sha(PLAN),totals=totals,
                criterion_passed=totals['candidate']>totals['R1'] and totals['candidate']>=totals['B0'],selection_only=True)


def development_pass():
    return dict(kind='round03-development-pass-v1',report_sha256=sha(HERE/'development-report.json'),
                model_sha256=load(PLAN)['policies']['candidate']['model_sha256'])


def audit_confirmation(reg,p):
    need(load(HERE/'development-report.json')==audit_development(reg,p)
         and load(HERE/'development-report.json')['criterion_passed'] is True
         and load(HERE/'development-pass.json')==development_pass(),'unproven development nomination')
    matrices={arm:scores('confirmation',arm,reg,p)[0] for arm in ARMS}
    r1,b0=paired(matrices['candidate'],matrices['R1']),paired(matrices['candidate'],matrices['B0'])
    return dict(kind='round03-confirmation-report-v1',plan_sha256=sha(PLAN),candidate_vs_R1_pp=r1,
                candidate_vs_B0_pp=b0,passed=threshold(r1,b0),criteria=RULE)


def public_ready():
    return dict(kind='round03-public-ready-v1',confirmation_report_sha256=sha(HERE/'confirmation-report.json'),
                model_sha256=load(PLAN)['policies']['candidate']['model_sha256'],public_total=500)


def audit_public(reg,p):
    need(load(HERE/'confirmation-report.json')==audit_confirmation(reg,p)
         and load(HERE/'confirmation-report.json')['passed'] is True
         and load(HERE/'public-ready.json')==public_ready(),'unproven confirmation gate')
    matrix,total=scores('public','candidate',reg,p)
    need(matrix.shape==(10,50),'not canonical 500 public episodes')
    return dict(kind='round03-public-audit-v1',plan_sha256=sha(PLAN),canonical_episodes=500,
                model_sha256=p['policies']['candidate']['model_sha256'],successes=total,no_promotion_claim=True)


def failure(phase,category,detail):
    doc=dict(kind='round03-terminal-failure-v1',phase=phase,category=category,detail=detail,
             plan_sha256=sha(PLAN) if PLAN.exists() else None,no_promotion_claim=True)
    same_or_write(HERE/f'{category}-failure-{phase}.json',doc)
    return 10 if category=='scientific' else 20


def run():
    phase='development'
    try:
        reg,p=plan()
        need(not list(HERE.glob('*-failure-*.json')) and not (HERE/'completion.json').exists(),
             'terminal evaluation exists; independently audit rather than restart')
        for phase,arms in (('development',ARMS),('confirmation',ARMS),('public',('candidate',))):
            for arm in arms:
                for task in TASKS:
                    if (HERE/phase/arm/task).exists():
                        audit_task(phase,arm,task,reg,p)
                    else:
                        launch(phase,arm,task)
            result={'development':audit_development,'confirmation':audit_confirmation,'public':audit_public}[phase](reg,p)
            same_or_write(HERE/f'{phase}-report.json' if phase!='public' else HERE/'public-audit.json',result)
            if phase=='development':
                if not result['criterion_passed']:
                    return failure(phase,'scientific',result)
                same_or_write(HERE/'development-pass.json',development_pass())
            elif phase=='confirmation':
                if not result['passed']:
                    return failure(phase,'scientific',result)
                same_or_write(HERE/'public-ready.json',public_ready())
        same_or_write(HERE/'completion.json',dict(kind='round03-completed-evaluation-v1',plan_sha256=sha(PLAN),
                      public_audit_sha256=sha(HERE/'public-audit.json'),public_successes=result['successes'],
                      no_promotion_claim=True))
        return 0
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        return failure(phase,'operational',dict(error=str(exc)))


def audit_result():
    """Read-only terminal diagnosis, including full reconstruction of a scientific fail."""
    reg,p=plan()
    files=list(HERE.glob('*-failure-*.json'))
    complete=(HERE/'completion.json').exists()
    need(len(files)+int(complete)==1,'require exactly one terminal evaluation result')
    if complete:
        from audit_completion import verify_complete
        proof=verify_complete()
        return dict(status='completed_no_promotion',complete_evidence=proof['complete_evidence'],
                    path=str(HERE/'completion.json'),public_successes=proof['official_public_successes'])
    file=files[0]
    doc=load(file)
    need(doc['kind']=='round03-terminal-failure-v1' and doc['plan_sha256']==sha(PLAN)
         and doc['phase'] in ('development','confirmation','public') and doc['category'] in ('scientific','operational')
         and doc['no_promotion_claim'] is True,'invalid terminal failure')
    if doc['category']=='scientific':
        need(doc['phase'] in ('development','confirmation'),'public score is report-only, not a scientific gate')
        phase=doc['phase']
        observed=(audit_development if phase=='development' else audit_confirmation)(reg,p)
        flag='criterion_passed' if phase=='development' else 'passed'
        need(observed==doc['detail']==load(HERE/(phase+'-report.json')) and observed[flag] is False,
             'scientific rejection not reproduced')
        forbidden=('development-pass.json','confirmation','public') if phase=='development' else ('public-ready.json','public')
        need(not any((HERE/name).exists() for name in forbidden),'downstream ran after scientific rejection')
    return dict(status=doc['category'],phase=doc['phase'],path=str(file),terminal_sha256=sha(file),complete_evidence=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='op',required=True)
    for op in ('check','predeclare','run','plan'):
        sub.add_parser(op)
    sub.add_parser('audit-result')
    a=sub.add_parser('task')
    a.add_argument('--phase',choices=('development','confirmation','public'),required=True)
    a.add_argument('--arm',choices=ARMS,required=True)
    a.add_argument('--task',choices=TASKS,required=True)
    a.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.op=='check':
        check();print('READY_READ_ONLY_NO_REGISTRATION')
    elif args.op=='predeclare':
        predeclare();print('REGISTERED',sha(REG))
    elif args.op=='run':
        raise SystemExit(run())
    elif args.op=='plan':
        print(json.dumps(plan()[1],indent=2,sort_keys=True))
    elif args.op=='audit-result':
        print(json.dumps(audit_result(),indent=2,sort_keys=True))
    else:
        need(args.execute,'task simulation requires explicit --execute')
        launch(args.phase,args.arm,args.task)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print('NOT_VERIFIED:',exc,file=sys.stderr)
        raise SystemExit(3)
