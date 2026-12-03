"""Training-only exact-FK and moving-handle arc calibration; no simulator."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pinocchio as pin
from kinematics import build_rby, solve_arm

E=Path(__file__).resolve().parents[2]
source=E/'repairs/fixture/train/T5/seed-4026/execution.npz'
z=np.load(source);h=z['diagnostics'];ctx=[json.loads(s) for s in z['fixture_context']]
ang=np.array([c['progress'] for c in ctx]);r=build_rby()
names=[f'{side}_arm_{i}' for side in ('right','left') for i in range(7)]
def q(st):return r.q_from_dict(dict(zip(names,st[:14])))
errors=[]
for st,row in zip(z['states'],h):
 r.fk(q(st));errors.append(float(np.linalg.norm(r.pose('right').translation-row[1:4])))
# For exact rigid handle representative, xy(theta)=hinge+R(-theta)*radius.
# TaskEnv.handle_point is an AABB slab-derived representative, not fixed material point;
# this residual decides whether extrapolating its motion is justified.
design=np.zeros((len(h)*2,4));target=h[:,4:6].ravel()
for i,a in enumerate(ang):
 c,s=np.cos(a),np.sin(a)
 design[2*i]=[1,0,c,s];design[2*i+1]=[0,1,-s,c]
coef=np.linalg.lstsq(design,target,rcond=None)[0]
res=(design@coef-target).reshape(-1,2)
out=dict(scope='T5/4026 train only, CPU kinematics not contact proof',
 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),fk_frames=len(errors),fk_max_error_m=max(errors),
 original_angle_required_rad=float(.6*np.pi/2),final_angle_rad=float(ang[-1]),
 max_handle_arc_residual_m=float(np.linalg.norm(res,axis=1).max()),
 mean_handle_arc_residual_m=float(np.linalg.norm(res,axis=1).mean()),
 fitted_hinge_xy=coef[:2].tolist(),fitted_radius_xy=coef[2:].tolist(),candidates=[])
if max(errors)>1e-5:raise RuntimeError('FK not calibrated')
# Conservative endpoint check only; exact touch surface is unknown.
r.fk(q(z['states'][400]));home_rotation=r.pose('right').rotation.copy()
ids=np.array([r.model.joints[r.model.getJointId(f'right_arm_{i}')].idx_q for i in range(7)])
for yaw in (0.,np.pi):
 orient=home_rotation@pin.AngleAxis(yaw,np.array([0.,0.,1.])).matrix()
 qi=q(z['states'][400])
 for theta in (ang[-1],.88,.95,1.05):
  c,s=np.cos(theta),np.sin(theta);xy=coef[:2]+np.array([[c,s],[-s,c]])@coef[2:]
  point=np.r_[xy,h[400,6]]
  qi,ep,er=solve_arm(r,'right',pin.SE3(orient,point),qi,max_iters=250)
  margin=float(min((qi[ids]-r.model.lowerPositionLimit[ids]).min(),(r.model.upperPositionLimit[ids]-qi[ids]).min()))
  out['candidates'].append(dict(yaw=yaw,angle=float(theta),point=point.tolist(),position_error_m=ep,rotation_error_rad=er,limit_margin_rad=margin))
out['status']='unresolved; do not implement speculative contact correction'
out['reason']='AABB-slab handle representative is not a material contact point. Endpoint IK alone cannot validate pushing behind partly-open door, collision-clear approach, contact normal, or exact hinge/door mesh geometry. Original plan uses live door link_box+joint anchor, not a fitted handle arc.'
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
