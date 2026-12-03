"""CPU-only reproduction of ledger semantic mismatch; no runtime initialization."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
GEOMETRY = PILOT.parent
E = GEOMETRY.parents[1]
PROJECT = E.parents[1] / 'workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer'
sys.path[:0] = [str(GEOMETRY), str(PROJECT / 'scripts')]
import admission_only as admission
import rby1_format as R

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# Compile only the pinned, pure ledger wrapper, never Runtime.__init__ or Isaac.
source = PILOT / 'pilot.py'
tree = ast.parse(source.read_text())
runtime = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Runtime')
apply = next(n for n in runtime.body if isinstance(n, ast.FunctionDef) and n.name == 'apply')
namespace = {'np': np}
exec(compile(ast.fix_missing_locations(ast.Module(body=[apply], type_ignores=[])), str(source), 'exec'), namespace)
witness = admission.exact_evidence()
parent = E / 'round-03-acquisition/autonomous/train/T4/seed-4037'
manifest = json.loads((parent / 'manifest.json').read_text())
env = SimpleNamespace(names=manifest['joint_names'], grip_open={})
recorded = []
rt = SimpleNamespace(R=R, env=env, actions=[], targets=[], contacts=[], admitted=False,
                     original_apply=lambda target: recorded.append(target.copy()))
for action, target in zip(witness[1], witness[2], strict=True):
    env.grip_open['right'], env.grip_open['left'] = bool(action[14] > .5), bool(action[15] > .5)
    namespace['apply'](rt, target.copy())
reconstructed = np.asarray(rt.actions)
mask = reconstructed != witness[1]
assert np.array_equal(np.asarray(rt.targets), witness[2])
assert np.array_equal(np.asarray(recorded), witness[2])
assert not mask[:, :14].any() and mask[:, 14:].any()
kwargs = dict(t=200, states16=witness[0], simulator_targets=np.asarray(rt.targets),
              observations=witness[3], drawer_context=witness[4],
              measured_joint_positions={admission.JOINTS[0]: -.043, admission.JOINTS[1]: .043})
bad = admission.decision(witness, applied_actions16=reconstructed, **kwargs)
assert bad == (None, 'different_original_states_or_applied_controls')
good = admission.decision(witness, applied_actions16=witness[1], **kwargs)
assert good[0] is not None and good[1] is None
# Above finger positions are synthetic test inputs, NOT actual pilot measurements.
log = E / 'logs/repair-r4-t4-4037-grid200-after-r5-rejection.log'
pending = PILOT / 'repairs/train/T4/seed-4037.pending'
error = json.loads((pending / 'error.json').read_text())
assert 'different_original_states_or_applied_controls' in error['error']
assert not (pending / 'execution.npz').exists()
assert not (pending / 'manifest.json').exists()
frames = {}
for camera in ('front', 'right', 'left'):
    files = sorted((pending / f'dataset/images/observation.images.{camera}/episode-000000').glob('frame-*.png'))
    frames[camera] = dict(count=len(files), first=files[0].name, last=files[-1].name)
    assert len(files) == 200 and files[-1].name == 'frame-000199.png'
paths = [source, GEOMETRY/'admission_only.py', E/'followup/code/iter_recap_drawer_followup.py',
         PROJECT/'scripts/rby1_format.py', parent/'execution.npz', parent/'manifest.json',
         PILOT/'trial-started.json', PILOT/'pilot-contract.json', pending/'error.json', log]
report = dict(kind='read-only-operational-refusal-cpu-witness-v1', physical_rollouts=0,
    diagnostic='policy_action_vs_binary_applied_ledger_semantics',
    mismatching_rows=int(np.any(mask, axis=1).sum()), mismatching_values=int(mask.sum()),
    mismatching_columns=np.flatnonzero(np.any(mask, axis=0)).tolist(),
    first_original=witness[1][0].tolist(), first_reconstructed=reconstructed[0].tolist(),
    applied_targets_bit_exact=True, arm_actions_bit_exact=True,
    refusal_reproduced=bad[1], synthetic_finger_values_not_actual_measurements=True,
    exact_raw_policy_ledger_control_passes_shape_admission=True,
    teacher_commands=0, teacher_count_basis='logged exception at observation before failure_evidence and Oracle creation; source control flow, not saved execution telemetry',
    pending_camera_frames=frames, completed_execution_present=False,
    actual_live_runtime_arrays_not_persisted=True,
    sha256={str(p):sha(p) for p in paths})
print(json.dumps(report, indent=2))
