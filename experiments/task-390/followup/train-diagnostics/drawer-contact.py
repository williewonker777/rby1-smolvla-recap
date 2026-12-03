"""CPU authored collision inventory, without PhysX cooking or simulator execution."""
import json
import sys
from pathlib import Path
import numpy as np
import project_paths as paths
sys.path.insert(0, str(paths.ROOT/'usd_deps'))
from pxr import Usd, UsdPhysics
from kinematics import build_rby

E=Path('<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations')
out={'status':'unresolved','collision_inventory':{}}
for label,path in [('robot',paths.RBY_USD),('scene',paths.ROOT/'environments/T04.usd')]:
 stage=Usd.Stage.Open(str(path))
 rows=[]
 for p in stage.Traverse():
  if not p.HasAPI(UsdPhysics.CollisionAPI):
   continue
  name=str(p.GetPath())
  if (label=='robot' and not any(x in name.lower() for x in ['left','camera','d405'])) or (label=='scene' and not any(x in name.lower() for x in ['drawer','cabinet'])):
   continue
  attrs={a.GetName():str(a.Get()) for a in p.GetAttributes() if
         any(x in a.GetName().lower() for x in ['approximation','contactoffset','restoffset','convex','sdf'])}
  points=p.GetAttribute('points')
  rows.append({'path':name,'type':p.GetTypeName(),'vertices':len(points.Get()) if points and points.Get() is not None else None,
               'collision_enabled':UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(),'cooking_attributes':attrs})
 out['collision_inventory'][label]=rows
p=E/'followup/repairs/t4-partial-pull-4025/train/T4/seed-4025/execution.npz'
z=np.load(p);r=build_rby();names=[f'{s}_arm_{i}' for s in ['right','left'] for i in range(7)]
rows=[]
for t in range(222,235):
 state=z['states'][t];values=dict(zip(names,state[:14]))
 for side,short,col in [('right','r',14),('left','l',15)]:
  values[f'gripper_finger_{short}1']=-float(state[col])*.045
  values[f'gripper_finger_{short}2']=float(state[col])*.045
 r.fk(r.q_from_dict(values))
 rows.append({'frame':t,'tcp_error_m':float(np.linalg.norm(r.pose('left').translation-z['diagnostics'][t,1:4])),
              'normalized_left_measured_opening':float(state[15]),
              'reconstructed_finger_joint_pair_m':[values['gripper_finger_l1'],values['gripper_finger_l2']]})
out['fk_and_open_finger_calibration']=rows
out['limitations']=[
 'Stored state16 stores mean finger spread, not independent actual finger joint positions. Symmetric reconstruction cannot calibrate each open finger volume under asymmetric contact.',
 'Authored collision meshes are not necessarily cooked PhysX shapes; approximation/decomposition and contact offsets must be resolved before claiming collision clearance.',
 'Stored execution has no contacting link, contact points, impulses or independent drawer body pose. Drawer joint travel gives translation but does not validate contact surfaces.',
 'TCP FK calibration alone cannot validate a proposed open-hand tangential approach. No candidate patch or further trial proposed.']
(E/'followup/train-diagnostics/drawer-contact.json').write_text(json.dumps(out,indent=2))
for key,rows in out['collision_inventory'].items():
 print(key,len(rows))
 for row in rows[:12]:print(row)
print('max TCP error',max(x['tcp_error_m'] for x in out['fk_and_open_finger_calibration']))
print('opening range',min(x['normalized_left_measured_opening'] for x in out['fk_and_open_finger_calibration']),max(x['normalized_left_measured_opening'] for x in out['fk_and_open_finger_calibration']))
