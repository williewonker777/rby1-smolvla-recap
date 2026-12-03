"""Virtual cumulative training corpus; parent/branch families never cross folds."""
import argparse
import hashlib
import json
from pathlib import Path
from build_recap_mixed import rollout_records, read_dataset, numeric_hash
import numpy as np

BASE_SHA = 'fd09ad415659f17b31249649a8add0c66f0d96cad21940db9525af936ef24863'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def video_hashes(root):
    result={str(p.relative_to(root)):sha(p) for p in sorted((root/'videos').rglob('*.mp4'))}
    if len(result)!=3:raise ValueError('Expected three rollout camera videos')
    return result


def validate_failure_proof(m,z,cutoff,n):
    proof=m['failure_proof']
    if proof['rule']=='iter_repair_empty_grasp_retreat_v1':
        from iter_recap_repair import failure_evidence
        if failure_evidence(z['diagnostics'][:cutoff+1])!=proof:
            raise ValueError('Incorrect new repair failure proof')
        if not np.array_equal(z['controller'],np.r_[np.zeros(cutoff),np.ones(n-cutoff)]):
            raise ValueError('Controller provenance mismatch')
    elif proof['rule'] in ('iter_fixture_stalled_retreat_v1','iter_partial_component_stall_v1'):
        if proof['rule']=='iter_fixture_stalled_retreat_v1':
            from iter_recap_fixture_repair import failure_evidence
        else:
            from iter_recap_partial_repair import failure_evidence
        contexts=[json.loads(v) for v in z['fixture_context'][:cutoff+1]]
        if failure_evidence(z['diagnostics'][:cutoff+1],contexts,m['task'])!=proof:
            raise ValueError('Invalid fixture/partial proof')
        if not np.array_equal(z['controller'],np.r_[np.zeros(cutoff),np.ones(n-cutoff)]):
            raise ValueError('Invalid fixture controller')
    elif proof['rule']=='closed8_hand_rise3cm_object_rise_under2cm':
        from collect_auto_recovery import failed_grasp
        if not failed_grasp(proof['history']):raise ValueError('Invalid first-generation failure proof')
    elif proof['rule']=='v2_closed15to50_empty_retreat':
        from collect_auto_recovery_v2 import failure_evidence
        if failure_evidence(z['diagnostics'][:cutoff+1])!=proof:
            raise ValueError('Invalid second-generation failure proof')
    else:raise ValueError('Unknown repair method')


def branch_record(path, eps, old, recent, seen):
    root = Path(path)
    m = json.loads((root/'manifest.json').read_text())
    family = f"{m['task']}:{m['seed']}"
    cutoff=m.get('prefix_actions')
    if cutoff is None:
        raise ValueError('No-takeover replay is not an additional trajectory')
    with np.load(root/'execution.npz') as execution:
        signature=numeric_hash(execution['states'],execution['actions'])
    if signature in seen or m['action_source']!='scripted_recovery' or m.get('split')!='train':
        raise ValueError('Duplicate or non-training branch')
    parents=[e for e in eps if e['family']==family and e['source']=='autonomous']
    if len(parents)!=1 or parents[0]['success']:
        raise ValueError('Branch needs one failed training parent')
    parent=(old if m['seed']<4025 else recent)/'train'/m['task']/f"seed-{m['seed']}"
    if sha(parent/'manifest.json')!=m.get('parent_manifest_sha256') or sha(parent/'execution.npz')!=m.get('parent_execution_sha256'):
        raise ValueError('Unbound branch parent')
    if not m.get('no_reset_after_takeover') or not m.get('failure_proof'):
        raise ValueError('Missing intervention evidence')
    rows=read_dataset(root/'dataset')
    if len(rows)!=1:raise ValueError('Branch must contain one episode')
    row=rows[0]; n=m['executed_actions']; h=parents[0]['horizon']
    success=m['success_original']
    if type(success)is not bool or type(cutoff)is not int or not 0<cutoff<n<=h or row['row_count']!=n:
        raise ValueError('Invalid branch boundary')
    if m.get('fps')!=15 or m.get('horizon')!=h or m.get('terminal_observation_index')!=n or m.get('success_label_source')!='success_original':
        raise ValueError('Branch terminal contract mismatch')
    if (success and (n>=h or m['official_steps']!=n+1)) or (not success and (n!=h or m['official_steps']!=n)):
        raise ValueError('False branch termination')
    with np.load(root/'execution.npz') as z,np.load(parent/'execution.npz') as q:
        validate_failure_proof(m,z,cutoff,n)
        if numeric_hash(z['states'],z['actions'])!=row['numeric_sha256']:raise ValueError('Branch parquet mismatch')
        if not np.array_equal(z['actions'][:cutoff],q['actions'][:cutoff]) or not np.array_equal(z['simulator_targets'][:cutoff],q['simulator_targets'][:cutoff]):
            raise ValueError('Branch prefix altered')
        if np.max(np.abs(z['states'][:cutoff+1]-q['states'][:cutoff+1]))>.05:raise ValueError('Replay diverged')
    with np.load(root/'terminal_observation.npz') as terminal:
        if terminal['state'].shape!=(16,) or not np.isfinite(terminal['state']).all():raise ValueError('Invalid terminal state')
        for cam,shape in [('front',(480,640,3)),('left',(640,480,3)),('right',(640,480,3))]:
            if terminal[cam].shape!=shape or terminal[cam].dtype!=np.uint8:raise ValueError('Invalid terminal camera')
    if row['instruction']!=parents[0]['instruction']:
        raise ValueError('Branch instruction mismatch')
    r={k:v for k,v in row.items() if k not in ('states','actions')}
    r.update(task=m['task'], seed=m['seed'], horizon=h, family=family,
           source='scripted_recovery',success=success,actor_start=cutoff,
           calibration=False,correction_verified=success,
           dataset_root=str((root/'dataset').resolve()),row_start=0,row_count=n,
           physical_episode_index=0,preterminal_actions=n,
           terminal_path=str((root/'terminal_observation.npz').resolve()),
           terminal_sha256=sha(root/'terminal_observation.npz'),
           source_episode_id='branch:'+sha(root/'manifest.json'),
           source_manifest_sha256=sha(root/'manifest.json'),
           branch_manifest_sha256=sha(root/'manifest.json'),
           parent_manifest_sha256=m['parent_manifest_sha256'],
           parent_execution_sha256=m['parent_execution_sha256'],
           video_sha256=video_hashes(root/'dataset'))
    seen.add(signature)
    return r


def build(base, old, recent, branches, base_only=False, failed_interventions=()):
    if sha(base/'recap_manifest.json') != BASE_SHA:
        raise ValueError('Unrecognized historical corpus')
    doc = json.loads((base/'recap_manifest.json').read_text())
    if len(doc['episodes'])!=700:raise ValueError('Historical count changed')
    physical=read_dataset(base)
    if len(physical)!=700:raise ValueError('Historical physical count changed')
    for want,got in zip(doc['episodes'],physical):
        if any(want[k]!=got[k] for k in ('row_start','row_count','numeric_sha256','instruction')):
            raise ValueError('Historical numeric metadata changed')
    eps = []
    for e in doc['episodes']:
        r = dict(e, dataset_root=str(base.resolve()), physical_episode_index=e['episode_index'],
                 family=f"{e['task']}:{e['seed']}", actor_start=0, calibration=False)
        if 'terminal_path' in r:
            r['terminal_path'] = str((base/r['terminal_path']).resolve())
        eps.append(r)
    videos={str(p.relative_to(base)):sha(p) for p in sorted((base/'videos').rglob('*.mp4'))}
    if not videos:raise ValueError('Missing base camera videos')
    if base_only:
        return dict(schema_version=1,base_manifest_sha256=BASE_SHA,base_video_sha256=videos,episodes=eps)
    horizons = {e['task']:e['horizon'] for e in eps}
    for task in horizons:
        for seed in range(4020 if task in ('T1','T2','T3') else 4025,4030):
            root = (old if seed<4025 else recent)/'train'/task/f'seed-{seed}'
            r = rollout_records(root,task,seed,horizons[task])[0]
            r.update(dataset_root=str((root/'dataset').resolve()), physical_episode_index=0,row_start=0,
                     family=f'{task}:{seed}', actor_start=0, calibration=seed>=4025,
                     terminal_path=str((root/'terminal_observation.npz').resolve()))
            r.pop("terminal_source",None)
            r["video_sha256"]=video_hashes(root/"dataset")
            eps.append(r)
    seen = set(); excluded=[]
    for path,expected_success in [(p,True) for p in branches]+[(p,False) for p in failed_interventions]:
        m=json.loads((Path(path)/'manifest.json').read_text())
        if m.get('prefix_actions') is None:
            excluded.append(dict(path=str(path),reason='no takeover; not a new training trajectory'))
            continue
        r=branch_record(path, eps, old, recent, seen)
        if r['success'] is not expected_success:raise ValueError('Branch index outcome mismatch')
        eps.append(r)
    if any(sum(e['task']==t for e in eps)>100 for t in horizons):raise ValueError('Task trajectory cap exceeded')
    for i,e in enumerate(eps):
        e['episode_index']=i
    return dict(schema_version=1,base_manifest_sha256=BASE_SHA,base_video_sha256=videos,episodes=eps,excluded=excluded)


def main():
    p=argparse.ArgumentParser()
    for key in ('base','old','recent','branches','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--base-only',action='store_true')
    a=p.parse_args()
    index={} if a.base_only else json.loads(a.branches.read_text())
    branches=index.get('accepted',[])
    d=build(a.base,a.old,a.recent,branches,a.base_only,index.get("failed_interventions",[]))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(d,f,indent=2)
    print('CORPUS',len(d['episodes']),a.output)

if __name__=='__main__':
    main()
