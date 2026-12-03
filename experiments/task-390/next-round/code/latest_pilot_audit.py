"""Narrow, separate T4/4030 supervised exploration; never opens the next full cohort."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from round2_repair import N, S, EXPL, check_outcome, required_policy, load, sha, save_new, need, plugin
from qualify_repair import verify_arrays, SHAPES
from collect_recap_rollouts import validate_saved_dataset, validate_observation
from build_recap_mixed import read_dataset

C=N/'code/iter_recap_latest_drawer_repair.py'
PILOT_REG=N/'pilot-repair-4030-registration.json'
PILOT_AUDIT=N/'pilot-repair-4030-audit.json'
ORIGINAL=EXPL/'autonomous/train/T4/seed-4030'
OUT=N/'repairs/train/T4/seed-4030'
WITNESS=S/'train-diagnostics/latest-r3-drawer-4030.json'
RANKING=S/'train-diagnostics/latest-r3-grasp.json'


def prereq():
    receipt=EXPL/'receipts/T4.json'
    r=load(receipt);p=load(ORIGINAL/'manifest.json'); w=load(WITNESS)
    policy=required_policy()
    need(r['evaluation_ineligible'] and r['split']=='train' and r['original_success'] is False
         and r['seed']==4030 and Path(r['episode_dir']).resolve()==ORIGINAL.resolve()
         and r['manifest_sha256']==sha(ORIGINAL/'manifest.json') and r['execution_sha256']==sha(ORIGINAL/'execution.npz')
         and r['terminal_sha256']==sha(ORIGINAL/'terminal_observation.npz') and
         r['behavior_policy_sha256']==w['policy_sha256']==policy['sha256'],
         'not the untouched registered latest T4 failure')
    check_outcome(p,'T4',4030,False,policy)
    need(p['executed_actions']==r['actual_actions']==516 and p['action_source']=='autonomous_policy'
         and w['diagnostic_only'] and not w['new_training_labels'] and len(w['frames'])==516
         and w['status']=='aligned_diagnostic_complete','missing actual matched witness')
    return p,dict(kind='one-training-only-r3-repair-pilot-v1',task='T4',seed=4030,train_only=True,independent_of_policy_scores=True,
        parent=str(ORIGINAL),child=str(OUT),collector=str(C),collector_sha256=sha(C),
        source_witness_sha256=sha(WITNESS),geometry_ranking_sha256=sha(RANKING),
        parent_receipt_sha256=sha(receipt),parent_manifest_sha256=r['manifest_sha256'],
        parent_execution_sha256=r['execution_sha256'],parent_terminal_sha256=r['terminal_sha256'],
        horizon=516,scope_decision='may be archived once as the same T4:4030 attempt if full next train collection is authorized; never substitute for 50 new parents or evaluate')


def register():
    _, doc=prereq()
    need(not OUT.exists() and not OUT.with_name('seed-4030.pending').exists()
         and not (N/'repair-registration.json').exists(),'pilot would overlap a prior trial or future production')
    save_new(PILOT_REG,dict(**doc,registered_unix_ns=time.time_ns()))
    print('REGISTERED_LATEST_POLICY_REPAIR_PILOT',sha(PILOT_REG))


def reap():
    reg=load(PILOT_REG)
    pm, doc=prereq()
    need(all(reg[k]==v for k,v in doc.items()),'registered latest pilot inputs changed')
    file=OUT/'manifest.json'; m=load(file)
    check_outcome(m,'T4',4030,m['success_original'],required_policy())
    need(file.stat().st_mtime_ns>=reg['registered_unix_ns'] and not (OUT/'error.json').exists()
         and m['action_source']=='scripted_recovery' and m['collector_sha256']==reg['collector_sha256']
         and m['parent_manifest_sha256']==reg['parent_manifest_sha256'] and m['parent_execution_sha256']==reg['parent_execution_sha256']
         and Path(m['parent']).resolve()==ORIGINAL.resolve() and m['no_reset_after_takeover'] is True,
         'not a completed unreset physical pilot with exact parent')
    for k in ('scene_sha256','sources_sha256','joint_names','action_names','instruction','camera_keys','physics_dt','self_collision'):
        need(m[k]==pm[k],'changed simulator contract '+k)
    fn=plugin(C).failure_evidence

    def first(data,task,limit):
        hist=data['diagnostics']; ctx=[json.loads(v) for v in data['fixture_context']]
        need(hist.shape==(len(data['actions']),13) and len(ctx)==len(hist),'bad detector witnesses')
        for i in range(limit):
            hit=fn(hist[:i+1],ctx[:i+1],task)
            if hit is not None: return i,hit
        return None,None

    with np.load(OUT/'execution.npz',allow_pickle=False) as x, np.load(ORIGINAL/'execution.npz',allow_pickle=False) as y:
        r=verify_arrays(m,pm,x,y,first)
        validate_saved_dataset(OUT/'dataset',x['states'],x['actions'],SHAPES)
    with np.load(OUT/'terminal_observation.npz',allow_pickle=False) as z:
        validate_observation(z['state'],z,SHAPES)
    [e]=read_dataset(OUT/'dataset')
    need(e['numeric_sha256']==r['numeric_sha256'] and e['instruction']==m['instruction']
         and e['row_count']==m['executed_actions'],'physical numeric mismatch')
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    return dict(kind='latest-trained-policy-physical-recovery-audit-v1',task='T4',seed=4030,family='T4:4030',
                child=str(OUT),parent=str(ORIGINAL),source='scripted_recovery',verified_only_for_train=True,
                original_success=m['success_original'],files_sha256=files,pilot_registration_sha256=sha(PILOT_REG),
                scientific_scope='latest_policy_train_no_eval',**r)


def read_audited_pilot():
    a=load(PILOT_AUDIT)
    need(a==reap(),'staged pilot no longer matches independently recomputed physical result')
    return a


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('register','audit'))
    a=cli.parse_args()
    if a.mode=='register': register()
    else:
        d=reap(); save_new(PILOT_AUDIT,d)
        print('R3_PILOT_REPLAY_VERIFIED',d['task'],d['seed'],d['original_success'],d['cut'],d['teacher_actions'])
