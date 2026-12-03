"""Cumulative train-only corpus, latest-behavior-only calibration, strict source joins."""
import argparse
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
E=Path(__file__).resolve().parents[2]
W=E.parents[1]/'workspaces/task-387-rby1-smolvla-recap'
sys.path[:0]=[str(E/'code/train-lib'),str(W/'lightwheel_rby1_transfer/vla_lab/scripts')]
from build_recap_mixed import read_dataset,rollout_records,numeric_hash
from iter_recap_corpus import sha,video_hashes
TASKS=tuple(f'T{i}' for i in range(1,11))
PRIOR_SHA='43e9db0c8f45596c1b41e0743a01f07dcb67c7cab7ae354bc18f9b012daf5ab4'

def verify_dependencies():
    for manifest,root in [(E/'code/training-seal.sha256',E/'code'),(E/'code/production-dependencies.sha256',W/'lightwheel_rby1_transfer')]:
        for line in manifest.read_text().splitlines():
            digest,name=line.split(maxsplit=1)
            if sha(root/name)!=digest:raise ValueError('Frozen dependency changed: '+name)


def need(ok,message):
    if not ok:raise ValueError(message)
def binding(e):return hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
def calibration_only(old,new):
    a=dict(old);b=dict(new);a.pop('calibration',None);b.pop('calibration',None)
    return a==b

def validate_physical(corpus):
    """Recheck actual numeric rows, terminals, and bound physical camera files."""
    groups=defaultdict(list)
    for e in corpus['episodes']:groups[e['dataset_root']].append(e)
    for root,es in groups.items():
        root=Path(root);physical={r['episode_index']:r for r in read_dataset(root)}
        for e in es:
            row=physical[e['physical_episode_index']]
            need(all(row[k]==e[k] for k in ('row_start','row_count','numeric_sha256','instruction')),'Numeric/source row changed')
            if e['source']!='oracle':
                need(sha(e['terminal_path'])==e['terminal_sha256'],'Terminal changed')
                with np.load(e['terminal_path']) as z:
                    need(z['state'].shape==(16,) and np.isfinite(z['state']).all(),'Terminal state')
                    for cam,shape in [('front',(480,640,3)),('left',(640,480,3)),('right',(640,480,3))]:need(z[cam].shape==shape and z[cam].dtype==np.uint8,'Terminal camera')
            for path,digest in e.get('video_sha256',{}).items():need(sha(root/path)==digest,'Video changed')
    if corpus.get('base_video_sha256'):
        root=Path(corpus['episodes'][0]['dataset_root'])
        for path,digest in corpus['base_video_sha256'].items():need(sha(root/path)==digest,'Base video changed')

def receipts(doc,origin):
    result=[]
    for record in doc['records']:
        if isinstance(record,str):
            path=Path(record);path=path if path.is_absolute() else origin.parent/path
            record=json.loads(path.read_text())
        result.append(record)
    return result

def latest_record(receipt,horizons):
    task=receipt['task'];seed=receipt['seed'];root=Path(receipt['episode_dir']).resolve()
    need(task in TASKS and type(seed)is int and 4030<=seed<=4034,'Non-latest task/seed')
    need(receipt['split']=='train','Nontraining receipt')
    for name,key in [('manifest.json','manifest_sha256'),('execution.npz','execution_sha256'),('terminal_observation.npz','terminal_sha256')]:need(sha(root/name)==receipt[key],'Receipt artifact changed')
    r=rollout_records(root,task,seed,horizons[task])[0]
    need(r['success']==receipt['original_success'] and r['preterminal_actions']==receipt.get('actual_actions',receipt.get('actions')) and r['numeric_sha256']==receipt['numeric_sha256'],'Receipt outcome/numeric mismatch')
    need(r['policy_sha256']==receipt['behavior_policy_sha256'],'Behavior policy mismatch')
    r.pop('terminal_source',None)
    r.update(dataset_root=str(root/'dataset'),physical_episode_index=0,row_start=0,family=f'{task}:{seed}',actor_start=0,calibration=True,terminal_path=str(root/'terminal_observation.npz'),video_sha256=video_hashes(root/'dataset'))
    return r

def verify_files(root,hashes):
    need(isinstance(hashes,dict) and hashes,'Missing child file audit')
    required={'manifest.json','execution.npz','terminal_observation.npz'}
    need(required.issubset(hashes),'Missing core audited files')
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    # Audit files must cover the physical dataset, including numeric, camera, meta joins.
    need({x for x in actual if x.startswith('dataset/')}.issubset(hashes),'Incomplete dataset file audit')
    for name,digest in hashes.items():
        path=Path(name);need(not path.is_absolute() and '..' not in path.parts,'Unsafe file audit path')
        need(sha(root/path)==digest,'Child file audit changed')

def child_record(audit,episodes):
    root=Path(audit['child']).resolve();parent=Path(audit['parent']).resolve();verify_files(root,audit['files_sha256'])
    m=json.loads((root/'manifest.json').read_text());task=audit['task'];seed=audit['seed'];family=f'{task}:{seed}'
    need(m['task']==task and m['seed']==seed and m['split']=='train' and m['action_source']=='scripted_recovery','Child source mismatch')
    need(0<=seed<10000 and task in TASKS,'Nontraining child family')
    cut=audit['cut'];need(m.get('prefix_actions')==cut,'Cutoff audit mismatch')
    parents=[e for e in episodes if e['family']==family and e['source']=='autonomous']
    need(len(parents)==1 and not parents[0]['success'],'Need one failed parent')
    p=parents[0];need(Path(p['dataset_root']).parent.resolve()==parent,'Parent source differs')
    need(sha(parent/'manifest.json')==m['parent_manifest_sha256'] and sha(parent/'execution.npz')==m['parent_execution_sha256'],'Parent hash mismatch')
    if cut is None:
        need(audit['teacher_actions']==0 and audit['original_success']is False and m['success_original']is False,'Invalid no-trigger outcome')
        return None
    rows=read_dataset(root/'dataset');need(len(rows)==1,'Child physical episode count');row=rows[0];n=m['executed_actions'];h=p['horizon'];success=m['success_original']
    need(type(success)is bool and success is audit['original_success'],'True child outcome mismatch')
    need(type(cut)is int and 0<cut<n<=h and n-cut==audit['teacher_actions'],'Invalid executed suffix')
    need(m.get('no_reset_after_takeover')is True and m.get('failure_proof') and m.get('fps')==15 and m.get('horizon')==h and m.get('terminal_observation_index')==n and m.get('success_label_source')=='success_original','Child intervention/terminal evidence missing')
    need((success and n<h and m['official_steps']==n+1) or (not success and n==h and m['official_steps']==n),'False termination')
    need(row['row_count']==n and row['instruction']==p['instruction'] and row['numeric_sha256']==audit['numeric_sha256'],'Child dataset mismatch')
    with np.load(root/'execution.npz') as z,np.load(parent/'execution.npz') as q:
        need(numeric_hash(z['states'],z['actions'])==row['numeric_sha256'],'Execution numeric mismatch')
        need(np.array_equal(z['actions'][:cut],q['actions'][:cut]) and np.array_equal(z['simulator_targets'][:cut],q['simulator_targets'][:cut]),'Altered parent prefix')
        need(np.max(np.abs(z['states'][:cut+1]-q['states'][:cut+1]))<=.05,'Replay divergence')
        if 'controller' in z:need(np.array_equal(z['controller'],np.r_[np.zeros(cut),np.ones(n-cut)]),'Controller ownership mismatch')
    r={k:v for k,v in row.items() if k not in ('states','actions')}
    r.update(task=task,seed=seed,horizon=h,family=family,source='scripted_recovery',success=success,actor_start=cut,calibration=False,correction_verified=success,dataset_root=str(root/'dataset'),physical_episode_index=0,preterminal_actions=n,terminal_path=str(root/'terminal_observation.npz'),terminal_sha256=sha(root/'terminal_observation.npz'),source_episode_id='branch:'+sha(root/'manifest.json'),source_manifest_sha256=sha(root/'manifest.json'),branch_manifest_sha256=sha(root/'manifest.json'),parent_manifest_sha256=m['parent_manifest_sha256'],parent_execution_sha256=m['parent_execution_sha256'],video_sha256=video_hashes(root/'dataset'))
    return r

def validate_repair_index(doc,latest,cohort_sha,registration_sha):
    need(doc.get('kind')=='round2-latest-policy-training-physical-interventions-v1' and doc.get('complete')is True and doc.get('eligible_for_specialist')is True and doc.get('valid_latest_behavior_rollouts')==50,'Incomplete latest repair index')
    need(doc['latest_cohort_sha256']==cohort_sha and doc['latest_repair_registration_sha256']==registration_sha,'Repair index provenance mismatch')
    expected={(r['task'],r['seed']) for r in latest if not r['original_success']}
    keys=[(r['task'],r['seed']) for r in doc['records']]
    need(len(keys)==len(set(keys)) and set(keys)==expected,'Missing/duplicate/unexpected failed-parent decision')
    for r in doc['records']:
        need(r.get('kind')=='latest-trained-policy-physical-recovery-audit-v1' and r.get('source')=='scripted_recovery' and r.get('verified_only_for_train')is True and r.get('scientific_scope')=='latest_policy_train_no_eval' and r.get('repair_registration_sha256')==registration_sha,'Unverified latest repair record')
        if r.get('accepted_source') is not None:need(r['accepted_source']=='true latest-policy TRAIN only','Invalid accepted source')
        if r['cut'] is None:need(r['original_success']is False and r['teacher_actions']==0,'Invalid no-takeover decision')
    wins=sum(r['cut'] is not None and r['original_success']is True for r in doc['records'])
    need(wins>0 and doc['corrected_successes']==wins,'No true latest corrective success/count mismatch')


def build(prior_path,cohort_path,children_path,partial=False,supplement=None):
    verify_dependencies()
    need(sha(prior_path)==PRIOR_SHA,'Unexpected audited798 prior snapshot')
    prior=json.loads(prior_path.read_text());validate_physical(prior)
    es=[dict(e,calibration=False) for e in prior['episodes']];horizons={e['task']:e['horizon'] for e in es}
    need(set(horizons)==set(TASKS) and len(es)==798,'Prior coverage')
    cohort=json.loads(cohort_path.read_text())
    if partial:
        rs=receipts(cohort,cohort_path)
        need(all(r.get('evaluation_ineligible')is True for r in rs),'Pilot receipt eligibility')
        pilot_path=E/'followup/next-behavior/registration.json';pilot=json.loads(pilot_path.read_text())
        for r in rs:
            need(r['registration_sha256']==sha(pilot_path) and r['behavior_policy_sha256']==pilot['previous_specialist_policy']['sha256'],'Pilot registration/policy mismatch')
            need(r['seed'] in pilot['authorized_pilot_only'].get(r['task'],[]) and Path(r['episode_dir']).resolve()==Path(pilot['output']).resolve()/'train'/r['task']/f"seed-{r['seed']}",'Unauthorized pilot root')
    else:
        need(cohort.get('kind')=='sealed-next-recap-train-cohort-v1' and cohort.get('rollouts_complete')is True and cohort.get('eligible_for_policy_evaluation')is False,'Unsealed full cohort')
        registration_path=cohort_path.parent/'full-registration.json'
        need(sha(registration_path)==cohort['registration_sha256'],'Full registration changed')
        registration=json.loads(registration_path.read_text())
        need(registration['kind']=='full-next-recap-train-acquisition-v1' and registration['seed_population']=={t:list(range(4030,4035)) for t in TASKS},'Full cohort population mismatch')
        need(cohort['calibration_cohort']==registration['seed_population'],'Calibration population mismatch')
        rs=cohort['episodes']
        for task in TASKS:
            task_receipt=json.loads((cohort_path.parent/'full-task-receipts'/f'{task}.json').read_text())
            need(task_receipt['registration_sha256']==cohort['registration_sha256'] and task_receipt['episodes']==[r for r in rs if r['task']==task],'Task receipt differs')
        need(all(r['behavior_policy_sha256']==registration['behavior_policy']['sha256'] and Path(r['episode_dir']).resolve()==Path(registration['output']).resolve()/'train'/r['task']/f"seed-{r['seed']}" for r in rs),'Policy/root differs from full registration')
    keys=[(r['task'],r['seed']) for r in rs];need(len(keys)==len(set(keys)),'Duplicate latest receipt')
    expected={(t,s) for t in TASKS for s in range(4030,4035)}
    complete=set(keys)==expected and cohort.get('rollouts_complete')is True
    need(complete or partial,'Incomplete latest cohort: diagnostic-partial only')
    need(set(keys).issubset(expected) and bool(keys),'Unexpected latest families')
    need(len({r['behavior_policy_sha256'] for r in rs})==1,'Mixed latest behavior policies')
    for r in sorted(rs,key=lambda r:(int(r['task'][1:]),r['seed'])):
        new=latest_record(r,horizons)
        need(new['instruction']==next(e['instruction'] for e in es if e['task']==new['task']),'Latest instruction differs')
        es.append(new)
    excluded=[];signatures={(e['family'],e['numeric_sha256']) for e in es}
    children={} if children_path is None else json.loads(children_path.read_text())
    if not partial:
        need(children_path is not None,'Production requires latest repair-index')
        registration_path=children_path.parent/'repair-registration.json'
        validate_repair_index(children,rs,sha(cohort_path),sha(registration_path))
    audits=[]
    for audit in children.get('records',[]):
        need(audit.get('verified_only_for_train')is True and audit.get('scientific_scope')=='latest_policy_train_no_eval','Missing latest-child audited source')
        need(audit['seed'] in range(4030,4035),'Nonlatest child in repair index')
        audits.append(audit)
    if supplement is not None:
        audit=json.loads(supplement.read_text())
        need(audit.get('kind')=='independent-targeted-repair-audit-v1' and audit.get('verified_only_for_train')is True and audit['task']=='T4' and audit['seed']==4025 and audit['original_success']is True,'Unqualified T4 supplemental success')
        audits.append(audit)
    for audit in audits:
        r=child_record(audit,es)
        if r is None:excluded.append(dict(path=audit['child'],reason='no takeover'));continue
        signature=(r['family'],r['numeric_sha256']);need(signature not in signatures,'Duplicate numeric execution');signatures.add(signature);es.append(r)
    need(all(n<=100 for n in Counter(e['task'] for e in es).values()),'Per-task trajectory cap')
    for i,e in enumerate(es):e['episode_index']=i
    doc=dict(prior,episodes=es,prior_corpus=str(prior_path.resolve()),prior_corpus_sha256=sha(prior_path),cohort_sha256=sha(cohort_path),children_sha256=None if children_path is None else sha(children_path),latest_seeds=list(range(4030,4035)),production_complete=complete and not partial,diagnostic_only=partial,excluded=excluded,supplement_sha256=None if supplement is None else sha(supplement))
    validate_physical(dict(episodes=es[798:]));return doc

def main():
    p=argparse.ArgumentParser()
    for name in ('prior','cohort','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--children',type=Path);p.add_argument('--supplement',type=Path);p.add_argument('--diagnostic-partial',action='store_true');a=p.parse_args()
    doc=build(a.prior,a.cohort,a.children,a.diagnostic_partial,a.supplement);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(doc,f,indent=2)
    print('CORPUS',len(doc['episodes']),'production_complete',doc['production_complete'])
if __name__=='__main__':main()
