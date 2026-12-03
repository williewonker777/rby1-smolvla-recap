"""Sequential, evidence-gated RECAP evaluator coordinator.

This program is the *only* evaluation orchestrator.  It uses runstage.bash for
one locked/metered Isaac job at a time and never treats a screen as promotion.
Exit 10 means a valid scientific screen/confirmation failure; exit 20 means an
operational or evidence-integrity failure.  --plan-only starts no simulator.
"""
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path

CODE=Path(__file__).resolve().parent
ROOT=CODE.parent

def module(name, path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
ev=module('recap_eval_gate',CODE/'evaluate_iteration.py')
vp=module('recap_promotion_verifier',CODE/'verify_promotion.py')
TASKS=ev.TASKS
SCIENCE_FAIL=10; OP_FAIL=20

def die(s): raise RuntimeError(s)
def load(p): return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tree_sha(p): return ev.sha_tree(p)[0]
def dump_once(p, obj):
    p=Path(p)
    if p.exists(): return load(p)
    p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); return obj

def verify_runstage(path):
    p=Path(path).resolve(); text=p.read_text()
    required=('meter_human_study.py','flock -x 8','registration.sha256','evaluation-fixtures.sha256','scene-fixtures.sha256','device_peak_mib<=15000')
    if not p.is_file() or not os.access(p,os.X_OK) or any(x not in text for x in required): die('runstage contract is not a metered locked fixture-verified runner')
    return p

def official_public_seeds(path):
    x=ev.seeds(path)
    if any(x[t]!=list(range(100000,100050)) for t in TASKS): die('official public cohort is not canonical 100000..100049 for every task')
    return x

def check_lineage(d, candidate):
    p=d/'lineage-verification.json'
    if not p.is_file(): die('missing root-owned lineage-verification.json')
    x=load(p); need=('fresh_verified_repairs','new_autonomous_episodes','critic_refit_passed','actor_consumed_corrections','all_train_only','same_parent_child_fold','canonical_eval_hashes_pass','fixed_anchor_sha256','candidate_sha256')
    if any(k not in x for k in need): die('lineage proof fields incomplete')
    if not (x['fresh_verified_repairs']>=1 and x['new_autonomous_episodes']>=50 and x['critic_refit_passed'] and x['actor_consumed_corrections']>0 and x['all_train_only'] and x['same_parent_child_fold'] and x['canonical_eval_hashes_pass'] and x['fixed_anchor_sha256']): die('lineage scientific gates did not pass')
    if x['candidate_sha256']!=ev.policy(candidate)['model_sha256']: die('lineage candidate hash differs from requested candidate')
    return x

def ensure_plan(d,candidate,r1,b0,public):
    if not (d/'screen-selection-addendum.json').is_file(): die('screen addendum was not predeclared')
    if not (d/'plan.json').exists(): ev.plan(d,candidate,r1,b0,public)
    p=ev.getplan(d)
    requested={'candidate':ev.policy(candidate),'R1':ev.policy(r1),'B0':ev.policy(b0)}
    # Files are tuples in memory but JSON arrays after plan serialization; tree hashes bind every file.
    if any(p['policies'][k].get('path')!=requested[k]['path'] or p['policies'][k].get('model_sha256')!=requested[k]['model_sha256'] or p['policies'][k].get('tree_sha256')!=requested[k]['tree_sha256'] for k in requested) or Path(p['public']['seeds_dir']).resolve()!=Path(public).resolve(): die('existing plan differs from requested immutable policy/public cohort')
    return p

def run_phase(d, phase, names, runner, workdir, execute):
    for t in TASKS:
        for n in names:
            target=d/phase/n/t
            if target.exists():
                # A complete receipt/output is not rerun.  Any partial result fails closed.
                plan=ev.getplan(d); hs=load(ROOT/'fixtures/eval_horizons.json')
                spec=plan[phase]; ss=ev.seeds(spec['seeds_dir'])[t]
                ev.audit_task(target,t,ss,plan['policies'][n],hs[t],True)
                continue
            ev.task_command(d,phase,n,t,str(runner),execute,workdir)

def threshold_report(d):
    n=load(d/'nomination.json'); h=load(ROOT/'fixtures/eval_horizons.json'); ids=n['confirmation_seeds']
    s={name:vp.scores(d/'confirm'/name,ids,n[name+'_sha256'],h) for name in ('candidate','R1','B0')}
    r1=vp.paired(s['candidate'],s['R1']); b0=vp.paired(s['candidate'],s['B0'])
    passed=r1[0]>=4.999999 and r1[1]>0 and b0[0]>=0 and b0[1]>-5
    return {'kind':'recap-independent-confirmation-threshold-v1','candidate_vs_R1_pp':r1,'candidate_vs_B0_pp':b0,'passed':passed,'scores':{k:int(v.sum()) for k,v in s.items()},'seed_count':len(ids),'verifier_sha256':sha(CODE/'verify_promotion.py'),'confirm_tree_sha256':tree_sha(d/'confirm')}

def scientific_failure(d, phase, details):
    return dump_once(d/f'scientific-failure-{phase}.json',{'kind':'recap-scientific-failure-v1','phase':phase,'created_unix_ns':time.time_ns(),'details':details,'no_public_evaluation_performed':not (d/'public').exists()})

def write_confirmation_pass(d, report):
    # Match the immutable JSON representation on retries (paired() returns tuples).
    report=json.loads(json.dumps(report,sort_keys=True))
    if not report['passed']: die('cannot issue confirmation pass for failed statistics')
    n=load(d/'nomination.json')
    doc={'kind':'recap-confirmation-pass-v1','created_unix_ns':time.time_ns(),'round':d.name,'candidate_sha256':n['candidate_sha256'],'candidate_tree_sha256':n['candidate_tree_sha256'],'nomination_sha256':sha(d/'nomination.json'),'confirmation_report_sha256':sha(d/'confirmation-report.json'),'threshold_report':report,'threshold_report_sha256':hashlib.sha256(json.dumps(report,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'frozen_before_public':True}
    old=d/'confirmation-pass.json'
    if old.exists():
        prior=load(old)
        stable=('kind','round','candidate_sha256','candidate_tree_sha256','nomination_sha256','confirmation_report_sha256','threshold_report','threshold_report_sha256','frozen_before_public')
        if any(prior.get(k)!=doc.get(k) for k in stable): die('existing confirmation pass does not match evidence')
        return prior
    return dump_once(old,doc)

def execute(d,candidate,r1,b0,public,runner,workdir,plan_only=False):
    verify_runstage(runner); official_public_seeds(public); check_lineage(d,candidate); plan=ensure_plan(d,candidate,r1,b0,public)
    summary={'round':d.name,'candidate':plan['policies']['candidate']['model_sha256'],'runner':str(Path(runner).resolve()),'public_seed_dir':str(Path(public).resolve()),'stages':[]}
    if plan_only:
        summary['plan_only']=True; summary['next']='screen candidate/R1/B0 x T1..T10, then immutable nomination only if screen criterion passes'; return summary
    run_phase(d,'screen',('candidate','R1','B0'),runner,workdir,True)
    report=load(d/'screen-report.json') if (d/'screen-report.json').exists() else ev.verify_screen(d)
    summary['stages'].append({'screen':report})
    if not report['criterion_passed']:
        scientific_failure(d,'screen',report); raise SystemExit(SCIENCE_FAIL)
    if not (d/'nomination.json').exists(): ev.nominate(d)
    run_phase(d,'confirm',('candidate','R1','B0'),runner,workdir,True)
    if not (d/'confirmation-report.json').exists(): ev.verify_confirm(d)
    tr=threshold_report(d); dump_once(d/'confirmation-threshold-report.json',tr); summary['stages'].append({'confirmation':tr})
    if not tr['passed']:
        scientific_failure(d,'confirmation',tr); raise SystemExit(SCIENCE_FAIL)
    write_confirmation_pass(d,tr)
    run_phase(d,'public',('candidate',),runner,workdir,True)
    # Registered verifier additionally requires lineage proof and public trace integrity.
    try: vp.main.__globals__['sys'].argv=[str(CODE/'verify_promotion.py'),d.name]; vp.main()
    except SystemExit as x:
        if x.code not in (None,0): raise RuntimeError('registered promotion verifier rejected complete artifacts')
    final={'kind':'recap-evaluation-pipeline-pass-v1','created_unix_ns':time.time_ns(),'confirmation_pass_sha256':sha(d/'confirmation-pass.json'),'public_tree_sha256':tree_sha(d/'public'),'registered_verifier_sha256':sha(CODE/'verify_promotion.py'),'result':'PROMOTION_VERIFIED'}
    dump_once(d/'evaluation-pipeline-report.json',final); summary['stages'].append({'public':final}); return summary

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--round',default='round-01');a.add_argument('--candidate',type=Path,required=True);a.add_argument('--r1',type=Path,required=True);a.add_argument('--b0',type=Path,required=True);a.add_argument('--public-seeds',type=Path,required=True);a.add_argument('--runner',type=Path,default=ROOT/'runstage.bash');a.add_argument('--workdir',type=Path,required=True);a.add_argument('--plan-only',action='store_true')
    z=a.parse_args(); d=ROOT/z.round
    if d.parent!=ROOT or not d.name.startswith('round-'): die('invalid direct round')
    try: print(json.dumps(execute(d,z.candidate,z.r1,z.b0,z.public_seeds,z.runner,z.workdir,z.plan_only),indent=2,sort_keys=True))
    except SystemExit: raise
    except Exception as e: print('OPERATIONAL_OR_EVIDENCE_FAILURE:',e,file=sys.stderr); raise SystemExit(OP_FAIL)
if __name__=='__main__': main()
