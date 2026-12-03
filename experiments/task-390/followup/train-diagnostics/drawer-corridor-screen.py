"""TRAIN-only conservative convex-envelope screen, not PhysX geometry equivalence."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
import project_paths as paths
sys.path.insert(0,str(paths.ROOT/'usd_deps'))
from pxr import Usd, UsdGeom
from kinematics import build_rby, solve_arm
import pinocchio as pin

E=Path('<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations')
r=build_rby();rs=r.stage
scene=Usd.Stage.Open(str(paths.ROOT/'environments/T04.usd'))
meta=paths.scene_metadata('T4');yaw=meta['robot_yaw_rad'];base=np.array(meta['robot_base_world'])
Rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
def matrix(prim):
 return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
def vertices(prim):
 pts=np.asarray(prim.GetAttribute('points').Get())
 T=matrix(prim);return pts@T[:3,:3].T+T[:3,3]
finger_path='/RBY1/left_gripper/ee_finger_l2'
finger=rs.GetPrimAtPath(finger_path)
mesh=rs.GetPrimAtPath(finger_path+'/collisions/finger_mesh')
inv=np.linalg.inv(matrix(finger))
local=vertices(mesh)@inv[:3,:3].T+inv[:3,3]
drawers=[]
for prim in scene.Traverse():
 if 'StorageFurniture136_Drawer001/Collisions/' in str(prim.GetPath()) and prim.GetTypeName()=='Mesh':
  pts=(vertices(prim)-base)@Rz
  drawers.append((str(prim.GetPath()),pts))
z=np.load(E/'followup/repairs/t4-partial-pull-4025/train/T4/seed-4025/execution.npz')
w=json.loads((E/'followup/train-diagnostics/drawer-contact-replay.json').read_text())
names=[f'{s}_arm_{i}' for s in ['right','left'] for i in range(7)]
def config(t):
 values=dict(zip(names,z['states'][t,:14]))
 values.update(w['frames'][t]['before']['finger_joints']['left'])
 values.update(w['frames'][t]['before']['finger_joints']['right'])
 return r.q_from_dict(values)
def overlaps(q,travel):
 r.fk(q);T=r.pose(finger_path);pts=local@T.rotation.T+T.translation
 A=ConvexHull(pts).equations
 hits=[]
 for name,raw in drawers:
  points=raw-np.array([travel,0,0])
  B=ConvexHull(points).equations
  both=np.vstack([A,B])
  # 1mm envelope inflation each shape: explicitly conservative, not cooked geometry.
  solved=linprog(np.zeros(3),A_ub=both[:,:3],b_ub=-both[:,3]+.001,
                 bounds=[(None,None)]*3,method='highs')
  if solved.success:hits.append(name.rsplit('/',1)[-1])
 return hits
out={'status':'unresolved_conservative_envelope_only','measured':[],'candidate':[],
     'finger_envelope_vertices':len(local),'drawer_parts':len(drawers),
     'inflation_each_shape_m':.001,'method':'convex-envelope intersection via linear feasibility'}
for t in range(186,246):
 q=config(t);travel=w['frames'][t]['before']['drawer_travel']
 hits=overlaps(q,travel)
 out['measured'].append({'state_index':t,'envelope_overlaps':hits,
  'reported_l2_contact_in_following_action':any(c['finger'] and c['drawer001'] for c in w['frames'][t]['raw_contacts'])})
# Hold x behind observed onset while matching nominal target y/z, then final x insertion.
q=config(186);r.fk(q);start=r.pose('left');R=config(233);r.fk(R);orient=r.pose('left').rotation.copy()
travel=w['frames'][186]['before']['drawer_travel']
handle=z['diagnostics'][186,4:7];goal=handle+[-.008,-.01,0]
safe_x=float(z['diagnostics'][220,1]-.01)
via=goal.copy();via[0]=safe_x
waypoints=[start.translation.copy(),via,goal]
for segment in range(2):
 for k in range(1,11):
  pos=waypoints[segment]+k/10*(waypoints[segment+1]-waypoints[segment])
  q,ep,er=solve_arm(r,'left',pin.SE3(orient,pos),q,max_iters=250)
  out['candidate'].append({'segment':segment,'fraction':k/10,'target':pos.tolist(),
                          'position_error_m':ep,'rotation_error_rad':er,
                          'envelope_overlaps':overlaps(q,travel)})
out['drawer_piece_bounds_at_takeover']={name.rsplit('/',1)[-1]: {'min': (pts-np.array([travel,0,0])).min(axis=0).tolist(), 'max': (pts-np.array([travel,0,0])).max(axis=0).tolist()} for name,pts in drawers}
out['candidate_geometry']={'safe_x':safe_x,'nominal_goal':goal.tolist(),
 'unchanged_drawer_travel':travel,'open_finger_source':'independent measured at original state186'}
out['limits']=['Full finger convex envelope fills concavities and is not cooked PhysX hull union.',
 'Drawer closed authored transform plus measured travel assumes authored zero agrees with live zero.',
 'No path can avoid endpoint configuration overlap while retaining that exact endpoint/orientation/opening; a false-positive envelope cannot establish true infeasibility.',
 'No body/camera/full-arm collision certificate; no GPU candidate authorized by this screen.']
(E/'followup/train-diagnostics/drawer-corridor-screen.json').write_text(json.dumps(out,indent=2))
print('measured classification matches',sum(bool(x['envelope_overlaps'])==x['reported_l2_contact_in_following_action'] for x in out['measured']),'of',len(out['measured']))
print('candidate overlapping',sum(bool(x['envelope_overlaps']) for x in out['candidate']),'of',len(out['candidate']))
print('last',out['candidate'][-1])
