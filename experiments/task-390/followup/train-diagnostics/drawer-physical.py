"""Read-only TRAIN artifact analysis; writes only the new numerical report."""
import hashlib
import json
from pathlib import Path
import numpy as np

E=Path('<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations')
p=E/'followup/repairs/t4-partial-pull-4025/train/T4/seed-4025'
m=json.loads((p/'manifest.json').read_text())
z=np.load(p/'execution.npz')
d=z['diagnostics']
progress=np.array([json.loads(x)['progress'] for x in z['fixture_context']])
stages=z['stages']
original=np.load(E/'autonomous/train/T4/seed-4025/execution.npz')
out={'status':'unresolved_no_new_trial_supported',
 'parent_prefix_exact':bool(np.array_equal(z['simulator_targets'][:186],original['simulator_targets'][:186])),
 'execution_sha256':hashlib.sha256((p/'execution.npz').read_bytes()).hexdigest(),
 'success_original':m['success_original'],'witnesses':m['recovery_witnesses'],'stages':[]}
for stage in dict.fromkeys(stages):
 ids=np.flatnonzero(stages==stage);a,b=int(ids[0]),int(ids[-1])
 out['stages'].append({'stage':str(stage),'start':a,'stop_inclusive':b,
  'progress_start_m':float(progress[a]),'progress_stop_m':float(progress[b]),
  'tcp_start':d[a,1:4].tolist(),'tcp_stop':d[b,1:4].tolist(),
  'handle_start':d[a,4:7].tolist(),'handle_stop':d[b,4:7].tolist(),
  'grip_open_unique':np.unique(d[a:b+1,0]).tolist()})
onset=int(np.flatnonzero((np.arange(len(d))>=186)&(progress<progress[186]-.001))[0])
out['regression']={'first_loss_over_1mm_frame':onset,
 'seconds_since_takeover':(onset-186)/15,
 'progress_at_takeover_m':float(progress[186]),
 'progress_at_guard_m':float(progress[234]),
 'lost_before_guard_m':float(progress[186]-progress[234]),
 'lost_final_m':float(progress[186]-progress[-1]),
 'handle_dx_before_guard_m':float(d[234,4]-d[186,4]),
 'tcp_to_live_handle_at_guard_m':float(d[234,12]),
 'all_suffix_gripper_open':bool(np.all(d[186:,0]==1))}
out['training_comparisons']=[]
for seed in [4025,4026,4027]:
 p=E/f'repairs/fixture/train/T4/seed-{seed}'
 zz=np.load(p/'execution.npz');dd=zz['diagnostics']
 pp=np.array([json.loads(x)['progress'] for x in zz['fixture_context']])
 out['training_comparisons'].append({'seed':seed,'samples':[
  {'frame':t,'progress_m':float(pp[t]),'distance_m':float(dd[t,12]),'grip_open':float(dd[t,0]),
   'tcp':dd[t,1:4].tolist(),'handle':dd[t,4:7].tolist()}
  for t in [100,120,140,155,178,186,222,234,300,380,400]],
  'progress_change_186_to234_m':float(pp[234]-pp[186])})
out['conclusions']=[
 'Regression is during open-finger pregrasp before any closure/pull: not post-grasp slip.',
 'Handle moves +x exactly opposite increasing drawer travel; geometric sign is consistent.',
 'Target was snapshotted before contact; excellent target tracking does not prove live-handle alignment.',
 'The approach and grasp offsets match original oracle.pull_drawer semantics; no evidence of implementation sign inversion.',
 'Contact body and collision geometry are not recorded. Relaxing regression tolerance or chasing the moved handle could push further closed.',
 'No new collector or GPU trial proposed without contact-resolved evidence or collision-certified alternative approach.']
(E/'followup/train-diagnostics/drawer-physical.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out['regression'],indent=2))
print('comparison changes',[(x['seed'],x['progress_change_186_to234_m']) for x in out['training_comparisons']])
