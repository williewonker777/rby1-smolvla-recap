"""Read-only completion audit of the existing RECAP goal, never a resume/promotion command."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from evaluate_iteration import audit_task, getplan, seeds, sha_file, policy
from verify_promotion import paired

E=Path(__file__).resolve().parents[1]
W=(E/'../../workspaces/task-387-rby1-smolvla-recap').resolve()
P=W/'lightwheel_rby1_transfer'
N=E/'next-round'
TASKS=[f'T{i}' for i in range(1,11)]
CANON={'R1':W/'runs/recap-pair/R1/deploy/pretrained_model',
       'B0':W/'runs/B0-oracle-25000/checkpoints/025000/pretrained_model'}
B0_ID='ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33'
ANCHOR='f511d2dcbd2b859e6f64b018ff9eb6cffa1864e6a460c272768d052bc28eac2f'


def load(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def gates(arrays):
    if arrays['candidate'].shape!=(10,20) or any(v.shape!=(10,20) for v in arrays.values()):
        raise ValueError('confirmation is not 200 paired outcomes per policy')
    a=paired(arrays['candidate'],arrays['R1']);b=paired(arrays['candidate'],arrays['B0'])
    require(a[0]>=4.999999 and a[1]>0 and b[0]>=0 and b[1]>-5,
            'paired confirmation did not prove improvement by declared criteria')
    return {'versus_R1_pp_and_lower95':[float(x) for x in a],
            'versus_B0_pp_and_lower95':[float(x) for x in b]}


def canonical():
    subprocess.run(['sha256sum','-c','--quiet','registration.sha256'],cwd=E,check=True)
    for f in ('scene-fixtures','evaluation-fixtures'):
        subprocess.run(['sha256sum','-c','--quiet',str(W/'score-recovery-20261126/checkout'/f'{f}.sha256')],check=True)
    subprocess.run(['sha256sum','-c','--quiet',str(W/'delivery-final/R1-DEPLOY.sha256')],cwd=CANON['R1'],check=True)
    sys.path[:0]=[str(P/'vla_lab/scripts'),str(P/'scripts')]
    from collect_recap_rollouts import policy_identity
    require(policy_identity(CANON['B0'])['sha256']==B0_ID,'original B0 identity drift')


def meter(phase,folder,label):
    rec=load(folder/'receipt.json'); m=load(E/'logs'/f'{label}-usage.json')
    require(rec['phase']==phase and rec['completed'] and rec['command']==m['command'] and
            m['exit_code']==0 and m['error'] is None and m['samples']>0 and m['device_peak_mib']<=15000,
            'evaluation not completed by frozen metered official runner')


def stale_or_not_ready(round_no):
    if round_no==1:
        d=E/'round-01'; f=d/'evaluation-pipeline-report.json'
    else:
        d=N; f=d/'completion.json'
    if not f.is_file():
        failed=sorted(x.name for x in d.glob('scientific-failure-*.json'))
        if failed:
            raise ValueError('scientific rejection, not goal completion: '+', '.join(failed))
        raise FileNotFoundError('no completed proof for '+d.name)
    return d,f


def common_final(p,d,phases,h,sids):
    vals={}; totals={}; hashes={}
    for arm in ('candidate','R1','B0'):
        pol=p['policies'][arm]
        if arm in CANON:
            require(Path(pol['path']).resolve()==CANON[arm].resolve() and policy(CANON[arm])['tree_sha256']==pol['tree_sha256'], 'unmatched comparison baseline')
        outputs=[]
        for t in TASKS:
            phase=phases[0];src=d/phase/arm/t
            audit_task(src,t,sids[t],pol,h[t],True)
            label=(f'eval-round2-{phase}-{arm}-{t}' if d==N else f'eval-round-01-{phase}-{arm}-{t}')
            meter(phase,src,label)
            ep=src/'episodes.json'
            outputs.append([r['success'] for r in load(ep)])
            hashes[f'{phase}/{arm}/{t}']=sha_file(ep)
        vals[arm]=np.array(outputs,float);totals[arm]=int(vals[arm].sum())
    public=0
    for t in TASKS:
        phase=phases[1];src=d/phase/'candidate'/t
        public+=audit_task(src,t,list(range(100000,100050)),p['policies']['candidate'],h[t],True)
        label=(f'eval-round2-{phase}-candidate-{t}' if d==N else f'eval-round-01-{phase}-candidate-{t}')
        meter(phase,src,label)
        hashes[f'{phase}/candidate/{t}']=sha_file(src/'episodes.json')
    return gates(vals),totals,public,hashes


def round1(d,f,h):
    lin=load(d/'lineage-verification.json'); proof=load(f); p=getplan(d)
    data=E/'branch-index.json'; m=load(data)
    require(proof['result']=='PROMOTION_VERIFIED' and proof['confirmation_pass_sha256']==sha_file(d/'confirmation-pass.json')
            and proof['registered_verifier_sha256']==sha_file(E/'code/verify_promotion.py'),'Round01 verifier/candidate gate mismatch')
    require(lin['critic_refit_passed'] and lin['same_parent_child_fold'] and lin['canonical_eval_hashes_pass'] and lin['all_train_only']
            and lin['fixed_anchor_sha256']==ANCHOR and lin['new_autonomous_episodes']==50
            and lin['fresh_verified_repairs']>0 and lin['new_verified_script_draws']>0
            and m['complete'] and sha_file(data)==lin['branch_index_sha256'],'required original training evidence missing')
    require(len({(v['task'],v['seed']) for v in m['new_parents']})==50 and
            all(4025<=v['seed']<=4029 for v in m['new_parents']),'original TRAIN cohort mismatch')
    for k,path in [('corpus_sha256','corpus.json'),('actor_run_sha256','specialist-ready/actor_run.json'),
                   ('candidate_cpu_smoke_sha256','specialist-ready/cpu-smoke.json'),
                   ('labels_sha256','value/value-labels.npz'),('value_report_sha256','value/value-report.json')]:
        require(sha_file(d/path)==lin[k],'training artifact changed: '+path)
    require(lin['candidate_sha256']==p['policies']['candidate']['model_sha256'],'different evaluated policy')
    n=load(d/'nomination.json')
    require(n['frozen_before_confirmation'] and n['candidate_sha256']==lin['candidate_sha256'],'unsealed nomination')
    sids=seeds(p['confirm']['seeds_dir'])
    require(all(sids[t]==n['confirmation_seeds']==list(range(9460,9480)) for t in TASKS),'Round01 held-out seed drift')
    return p,sids,('confirm','public'),{'train_episodes':lin['corpus_episodes'],'genuine_new_recoveries':lin['fresh_verified_repairs'],
                                        'actual_recovery_draws':lin['new_verified_script_draws']}


def round2(d,f,h):
    sys.path.insert(0,str(N/'code'))
    from eval_round2 import plan,verify_result
    r,p=plan();a=load(N/'candidate-lineage-attestation.json'); registry=Path(a['source_registry'])
    src=load(registry); parts=src['bound_files']
    require(src['all_train_only'] and src['fixed_anchor_sha256']==ANCHOR and
            src['latest_autonomous_draws']>0 and src['latest_verified_repair_draws']>0 and src['valid_latest_parents']==50 and
            a['verified'] and a['all_train_only'] and a['candidate_sha256']==p['policies']['candidate']['model_sha256'] and
            sha_file(registry)==a['source_registry_sha256'],'missing latest policy actual learning/data proof')
    require(all(sha_file(Path(v['path']))==v['sha256'] for v in parts.values()),'Round02 source artifact drift')
    m=load(Path(parts['latest_interventions']['path']))
    require(m['complete'] and m['corrected_successes']>0 and m['eligible_for_specialist'],'no true latest recovery')
    result=verify_result()
    require(result['status']=='completed_no_promotion' and result['path']==str(f),'Round02 evaluation proof incomplete')
    sids=r['confirmation']['seeds']
    require(all(sids[t]==list(range(9500,9520)) for t in TASKS),'Round02 held-out seed drift')
    return p,sids,('confirmation','public'),{'train_episodes':src['train_episodes'],'genuine_new_recoveries':m['corrected_successes'],
                                             'actual_recovery_draws':src['latest_verified_repair_draws']}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--round',type=int,choices=(1,2),required=True); a=ap.parse_args()
    d,f=stale_or_not_ready(a.round)
    canonical();h=load(E/'fixtures/eval_horizons.json')
    p,sids,phases,learning=(round1 if a.round==1 else round2)(d,f,h)
    m,counts,pub,hashes=common_final(p,d,phases,h,sids)
    print(json.dumps(dict(kind='native-objective-full-evidence-audit-v1',round=a.round,complete_evidence=True,
        learned_policy=p['policies']['candidate'],gates=m,confirmation_counts=counts,
        confirmation_outcomes_per_policy=200,official_public_successes=pub,official_public_episodes=500,
        completion_receipt_sha256=sha_file(f),paired_outcome_sha256=hashes,training=learning,
        staged_only_no_policy_overwrite=True),sort_keys=True,indent=2))


if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print('NOT_COMPLETION_EVIDENCE:',exc,file=sys.stderr)
        raise SystemExit(3)
