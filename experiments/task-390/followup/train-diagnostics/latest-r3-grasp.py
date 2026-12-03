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
z=np.load(E/'followup/next-behavior/autonomous/train/T4/seed-4030/execution.npz')
w=json.loads((E/'followup/train-diagnostics/latest-r3-drawer-4030.json').read_text())
names=[f'{s}_arm_{i}' for s in ['right','left'] for i in range(7)]
def config(t):
 values=dict(zip(names,z['states'][t,:14]))
 values.update(w['frames'][t]['before']['finger_joints']['left'])
 values.update(w['frames'][t]['before']['finger_joints']['right'])
 return r.q_from_dict(values)
import itertools
# Collider1 is the bar;2/3 its mounts.4..9 are broad drawer panels.
travel=w['frames'][180]['before']['drawer_travel']
obstacles=[]
for name,points in drawers:
 points=points-[travel,0,0]
 obstacles.append((name.rsplit('/',1)[-1],points,ConvexHull(points).equations))
shapes=[]
for link,tail in [('ee_finger_l1','collisions/finger_mesh'),('ee_finger_l2','collisions/finger_mesh'),
                  ('ee_left','collision_hull_body'),('ee_left','collision_hull_camera')]:
 body='/RBY1/left_gripper/'+link
 inv=np.linalg.inv(matrix(rs.GetPrimAtPath(body)))
 pts=vertices(rs.GetPrimAtPath(body+'/'+tail))
 local_pts=pts@inv[:3,:3].T+inv[:3,3]
 shapes.append((link+'/'+tail,body,local_pts))
def collisions(q, inflation=.001):
 r.fk(q);hits=[]
 for label,body,points in shapes:
  T=r.pose(body);pts=points@T.rotation.T+T.translation
  A=None
  for name,ob,B in obstacles:
   if np.any(pts.max(0)+2*inflation<ob.min(0)) or np.any(ob.max(0)+2*inflation<pts.min(0)):continue
   if A is None:A=ConvexHull(pts).equations
   both=np.vstack([A,B])
   lp=linprog(np.zeros(3),A_ub=both[:,:3],b_ub=-both[:,3]+inflation,
              bounds=[(None,None)]*3,method='highs')
   if lp.success:hits.append([label,name])
 return hits
def frame(a,c):
 zz=-a/np.linalg.norm(a);xx=c-np.dot(c,zz)*zz;xx/=np.linalg.norm(xx)
 return np.column_stack([xx,np.cross(zz,xx),zz])
def is_panel(hit):
 return any('Collider'+str(i)+'_' in hit[1] for i in range(4,10))
start=config(180);r.fk(start);start_pose=r.pose('left')
handle=np.array(w['frames'][180]['before']['handle'])
fids=[r.model.joints[r.model.getJointId(n)].idx_q for n in ['gripper_finger_l1','gripper_finger_l2']]
aids=[r.model.joints[r.model.getJointId('left_arm_'+str(i))].idx_q for i in range(7)]
results=[]
for beta,gamma,dx,dz in itertools.product([40,50,60],[40,60],[-.02,-.008,0.],[0.,.01]):
 b,g=np.radians([beta,gamma]);c=np.array([np.sin(b),0,np.cos(b)])
 approach=np.cos(g)*np.array([np.cos(b),0,-np.sin(b)])+np.sin(g)*np.array([0,-1,0])
 rotations=[frame(approach,c),frame(approach,-c)]
 orient=min(rotations,key=lambda R:np.linalg.norm(pin.log3(start_pose.rotation.T@R)))
 goal=handle+[dx,-.01,dz]
 q,ep,er=solve_arm(r,'left',pin.SE3(orient,goal),start,max_iters=250)
 margin=float(min(np.min(q[aids]-r.model.lowerPositionLimit[aids]),np.min(r.model.upperPositionLimit[aids]-q[aids])))
 row=dict(beta=beta,gamma=gamma,dx=dx,dz=dz,position_error=ep,rotation_error=er,joint_margin=margin)
 if ep>.005 or er>.05 or margin<.05:
  row['status']='ik_reject';results.append(row);continue
 row['open_hits']=collisions(q)
 if row['open_hits']:
  row['status']='open_endpoint_reject';results.append(row);continue
 close=[];first=None
 for opening in [.035,.025,.015,.005,0.]:
  qq=q.copy();qq[fids]=[-opening,opening]
  hits=collisions(qq);close.append({'opening':opening,'hits':hits})
  if hits and first is None:first=close[-1]
 row['closing_sweep']=close
 if first is None or any(is_panel(h) or not h[0].startswith('ee_finger') for h in first['hits']):
  row['status']='close_contact_reject';results.append(row);continue
 # Require both fingers' intended handle overlap before any panel/body event.
 if any(is_panel(h) for x in close for h in x['hits']):
  row['status']='later_panel_in_binary_close';results.append(row);continue
 fingers={h[0].split('/')[0] for x in close for h in x['hits']}
 if not {'ee_finger_l1','ee_finger_l2'}<=fingers:
  row['status']='no_two_finger_handle_certificate';results.append(row);continue
 row['status']='endpoint_close_screen_pass';results.append(row)
out={'status':'offline_screen_not_simulation_proof','variants':results,
 'grasp_bar':'Collider1','handle_mounts':['Collider2','Collider3'],'panels':'Collider4..9',
 'model':'both finger convex envelopes and hand/camera hulls;1mm inflation each; observed true independent start finger positions',
 'binary_close':'sampled geometric sweep only, not continuous public-action aperture command'}
for row in results:
 if row['status']!='endpoint_close_screen_pass':continue
 b,g=np.radians([row['beta'],row['gamma']]);c=np.array([np.sin(b),0,np.cos(b)])
 approach=np.cos(g)*np.array([np.cos(b),0,-np.sin(b)])+np.sin(g)*np.array([0,-1,0])
 orient=min([frame(approach,c),frame(approach,-c)],key=lambda R:np.linalg.norm(pin.log3(start_pose.rotation.T@R)))
 goal=handle+[row['dx'],-.01,row['dz']]
 pre=goal-.10*approach+[0,0,.02]
 q=start.copy();path=[];poses=[(start_pose.translation,start_pose.rotation),(pre,orient),(goal,orient)]
 seconds=0.
 for segment in range(2):
  p0,R0=poses[segment];p1,R1=poses[segment+1]
  delta=pin.log3(R0.T@R1)
  seconds+=max(np.linalg.norm(p1-p0)/(.12 if segment==0 else .05),np.linalg.norm(delta)/.9)+1.5
  for k in range(1,21):
   ratio=k/20;point=p0+ratio*(p1-p0);rotation=R0@pin.exp3(delta*ratio)
   q,ep,er=solve_arm(r,'left',pin.SE3(rotation,point),q,max_iters=250)
   hits=collisions(q)
   path.append({'segment':segment,'fraction':ratio,'position_error':ep,'rotation_error':er,'hits':hits,'clear_2mm':not collisions(q,.002)})
 row['approach_path']=path
 row['approach_seconds_upper_estimate']=seconds
 row['open_endpoint_clear_inflation_each_m']=[inf for inf in [.001,.002,.003,.004,.005] if not collisions(q,inf)]
 if any(x['hits'] or x['position_error']>.005 or x['rotation_error']>.05 for x in path):
  row['status']='approach_reject'
 else:row['status']='sampled_geometry_candidate'

from collections import Counter
out['counts']=dict(Counter(x['status'] for x in results))
import hashlib
out['witness_sha256']=hashlib.sha256((E/'followup/train-diagnostics/latest-r3-drawer-4030.json').read_bytes()).hexdigest()
out['execution_sha256']=hashlib.sha256((E/'followup/next-behavior/autonomous/train/T4/seed-4030/execution.npz').read_bytes()).hexdigest()
out['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
out['selected']={'beta':40,'gamma':40,'dx':-.02,'dz':.01,'reason':'ties maximal tested clearance2mm per shape; greater joint margin and both fingers contact handle earlier during binary close'}

(E/'followup/train-diagnostics/latest-r3-grasp.json').write_text(json.dumps(out,indent=2))
print(out['counts'])
for row in results:
 if 'approach_path' in row:print(row['dz'], row['status'],row['joint_margin'],sum(x['clear_2mm'] for x in row['approach_path']),row['open_endpoint_clear_inflation_each_m'])
