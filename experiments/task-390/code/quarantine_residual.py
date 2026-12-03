"""Verify the single registered supplemental attempt's raw trace, quarantine instead of fabricating its missing outcome manifest."""
from hashlib import file_digest
import json
from pathlib import Path
import numpy as np

E=Path(__file__).resolve().parents[1]
def sha(f):
    with f.open('rb') as s:return file_digest(s,'sha256').hexdigest()
def load(f): return json.loads(f.read_text())

def audit():
    from collect_recap_rollouts import validate_observation, validate_saved_dataset
    w=(E/'../../workspaces/task-387-rby1-smolvla-recap').resolve()
    c=E/'repairs/ketchup-residual-v1/train/T3/seed-4022.pending'
    par=w/'human-correction-study/control/train/T3/seed-4022'
    reg=E/'round-01/residual-training-addendum.json'
    error=load(c/'error.json')
    assert "iter_recap_repair.py" in error["traceback"] and 'FileNotFoundError' in error['error']
    assert 'detector_source_sha256' in error['traceback'] and not (c.parent/'seed-4022/manifest.json').exists()
    assert sha(reg)=='2f8d0ea213a26a68896e2d3316526c3404c32f12ebe4bc6f4c0ce113c6d0724c'
    m=load(par/'manifest.json'); assert m['split']=='train' and m['seed']==4022 and m['success_original'] is False
    with np.load(c/'execution.npz',allow_pickle=False) as z,np.load(par/'execution.npz',allow_pickle=False) as q:
        stages=z['stages']; n=len(stages); active=np.flatnonzero(z['controller']); cut=int(active[0])
        assert n==m['horizon']==760 and cut==85 and np.array_equal(active,np.arange(cut,n)) and stages[-1]=='residual_rejected:pregrasp_failed'
        assert np.array_equal(z['actions'][:cut],q['actions'][:cut]) and np.array_equal(z['simulator_targets'][:cut],q['simulator_targets'][:cut])
        assert np.isfinite(z['states']).all() and float(np.abs(z['states'][:cut+1]-q['states'][:cut+1]).max())<=.05
        shapes=dict(front=(480,640),left=(640,480),right=(640,480))
        validate_saved_dataset(c/'dataset',z['states'],z['actions'],shapes)
        reject=int(np.flatnonzero(stages=='residual_rejected:pregrasp_failed')[0])
        assert reject==200 and np.all(stages[reject:]=='residual_rejected:pregrasp_failed')
    with np.load(c/'terminal_observation.npz',allow_pickle=False) as z: validate_observation(z['state'],z,shapes)
    return dict(kind='incomplete-registered-supplement-quarantine',task='T3',seed=4022,split='train',
      eligible_for_actor=False,eligible_for_value=False,original_success_manifest=None,
      n_actions=n,prefix_actions=cut,stopped_before_gripper_close_at=reject,first_failure='measured_pregrasp_gate',
      interpretation='Full original 760-action horizon, original check executes before each action, no early success; finalized numeric and RGB artifacts verify rejection-before-grasp. Missing source-path receipt prevented collector from sealing its manifest; no positive OR negative label reconstructed for training.',
      registration_sha256=sha(reg),collector_sha256=sha(E/'code/repair_round01_ketchup_residual.py'),
      parent_manifest_sha256=sha(par/'manifest.json'),parent_execution_sha256=sha(par/'execution.npz'),quarantine_path=str(c),
      all_file_sha256={str(p.relative_to(c)):sha(p) for p in sorted(c.rglob('*')) if p.is_file()},
      no_rerun=True)
if __name__=='__main__':
    out=E/'round-01/residual-quarantine.json'
    doc=audit()
    if out.exists(): assert doc==load(out)
    else:
        with out.open('x') as f: json.dump(doc,f,indent=2)
    print('QUARANTINED',doc['task'],doc['seed'],doc['n_actions'],'not a training sample')
