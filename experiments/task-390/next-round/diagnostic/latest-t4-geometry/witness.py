"""CPU-only static geometry; measured arms, proxy finger apertures, no Isaac."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
import project_paths as paths
sys.path.insert(0, str(paths.ROOT/'usd_deps'))
from pxr import Usd, UsdGeom
from kinematics import build_rby, solve_arm
import pinocchio as pin

O=Path(__file__).resolve().parent
E=O.parents[2]
N=E/'next-round'
APERTURES=(.035,.040,.045,.050)
NAMES=[f'{s}_arm_{i}' for s in ('right','left') for i in range(7)]

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(p.read_text())

def matrix(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

def vertices(prim):
    pts=np.asarray(prim.GetAttribute('points').Get())
    t=matrix(prim)
    return pts@t[:3,:3].T+t[:3,3]

class Geometry:
    def __init__(self):
        self.r=build_rby()
        scene=Usd.Stage.Open(str(paths.ROOT/'environments/T04.usd'))
        meta=paths.scene_metadata('T4')
        yaw=meta['robot_yaw_rad']; base=np.asarray(meta['robot_base_world'])
        rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
        self.raw=[]
        for p in scene.Traverse():
            if 'StorageFurniture136_Drawer001/Collisions/' in str(p.GetPath()) and p.GetTypeName()=='Mesh':
                self.raw.append((str(p.GetPath()).rsplit('/',1)[-1],(vertices(p)-base)@rz))
        need(len(self.raw)==9,'unexpected drawer authored meshes')
        self.shapes=[]
        for link,tail in [('ee_finger_l1','collisions/finger_mesh'),('ee_finger_l2','collisions/finger_mesh'),('ee_left','collision_hull_body'),('ee_left','collision_hull_camera')]:
            body='/RBY1/left_gripper/'+link
            inv=np.linalg.inv(matrix(self.r.stage.GetPrimAtPath(body)))
            points=vertices(self.r.stage.GetPrimAtPath(body+'/'+tail))
            self.shapes.append((link+'/'+tail,body,points@inv[:3,:3].T+inv[:3,3]))
        self.fids=[self.r.model.joints[self.r.model.getJointId(n)].idx_q for n in ('gripper_finger_l1','gripper_finger_l2')]
        self.aids=[self.r.model.joints[self.r.model.getJointId('left_arm_'+str(i))].idx_q for i in range(7)]

    def config(self,state,aperture):
        values=dict(zip(NAMES,state[:14]))
        values.update(gripper_finger_l1=-aperture,gripper_finger_l2=aperture,gripper_finger_r1=-.045,gripper_finger_r2=.045)
        return self.r.q_from_dict(values)

    def obstacles(self,travel):
        self.obs=[]
        for name,raw in self.raw:
            pts=raw-[travel,0,0]
            self.obs.append((name,pts,ConvexHull(pts).equations))

    def hits(self,q,inf=.001):
        self.r.fk(q); hits=[]
        for label,body,local in self.shapes:
            t=self.r.pose(body); pts=local@t.rotation.T+t.translation; A=None
            for name,ob,B in self.obs:
                if np.any(pts.max(0)+2*inf<ob.min(0)) or np.any(ob.max(0)+2*inf<pts.min(0)): continue
                if A is None: A=ConvexHull(pts).equations
                C=np.vstack((A,B))
                if linprog(np.zeros(3),A_ub=C[:,:3],b_ub=-C[:,3]+inf,bounds=[(None,None)]*3,method='highs').success:
                    hits.append([label,name])
        return hits

def frame(a,c):
    z=-a/np.linalg.norm(a); x=c-np.dot(c,z)*z; x/=np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))

def candidate(g,states,diag,travel,t):
    start=g.config(states[t],.045); g.r.fk(start); pose=g.r.pose('left')
    measured=diag[t,1:4]; need(np.linalg.norm(pose.translation-measured)<1e-6,'wrong measured arm mapping')
    b,gamma=np.radians([40,40]); c=np.array([np.sin(b),0,np.cos(b)])
    approach=np.cos(gamma)*np.array([np.cos(b),0,-np.sin(b)])+np.sin(gamma)*np.array([0,-1,0])
    orientation=min([frame(approach,c),frame(approach,-c)],key=lambda R:np.linalg.norm(pin.log3(pose.rotation.T@R)))
    goal=diag[t,4:7]+[-.020,-.010,.010]; pre=goal-.10*approach+[0,0,.02]
    g.obstacles(travel[t])
    q,ep,er=solve_arm(g.r,'left',pin.SE3(orientation,goal),start,max_iters=250)
    margin=float(min(np.min(q[g.aids]-g.r.model.lowerPositionLimit[g.aids]),np.min(g.r.model.upperPositionLimit[g.aids]-q[g.aids])))
    endpoints=[]
    for aperture in APERTURES:
        qq=q.copy(); qq[g.fids]=[-aperture,aperture]
        endpoints.append(dict(proxy_aperture_m=aperture,hits_1mm=g.hits(qq),hits_2mm=g.hits(qq,.002)))
    closing=[]
    for opening in (.035,.025,.015,.005,0.):
        qq=q.copy(); qq[g.fids]=[-opening,opening]
        closing.append(dict(proxy_aperture_m=opening,hits=g.hits(qq)))
    path=[]; qq=start.copy(); seconds=0.
    poses=[(pose.translation,pose.rotation),(pre,orientation),(goal,orientation)]
    for seg in range(2):
        p0,R0=poses[seg];p1,R1=poses[seg+1];delta=pin.log3(R0.T@R1)
        seconds+=max(np.linalg.norm(p1-p0)/(.12 if seg==0 else .05),np.linalg.norm(delta)/.9)+1.5
        for k in range(1,21):
            u=k/20
            qq,pe,re=solve_arm(g.r,'left',pin.SE3(R0@pin.exp3(delta*u),p0+(p1-p0)*u),qq,max_iters=250)
            apertures=[]
            for a in (.040,.045,.050):
                test=qq.copy();test[g.fids]=[-a,a]
                apertures.append(dict(proxy_aperture_m=a,hits_1mm=g.hits(test),hits_2mm=g.hits(test,.002)))
            path.append(dict(segment=seg,fraction=u,position_error_m=pe,rotation_error_rad=re,proxy_apertures=apertures))
    return dict(beta=40,gamma=40,offset_m=[-.020,-.010,.010],takeover=t,
        measured_TCP_m=measured.tolist(),goal_m=goal.tolist(),endpoint_position_error_m=ep,endpoint_rotation_error_rad=er,
        endpoint_joint_margin_rad=margin,endpoint_proxy_apertures=endpoints,closing_geometric_samples=closing,
        approach_seconds_estimate=seconds,remaining_original_actions=516-t,path=path,
        nominal_path_clear_1mm=all(not v['proxy_apertures'][1]['hits_1mm'] and v['position_error_m']<.005 and v['rotation_error_rad']<.05 for v in path),
        sensitivity_path_clear_1mm=all(not a['hits_1mm'] for v in path for a in v['proxy_apertures']))

def run():
    g=Geometry();results=[]
    for seed in (4032,4034):
        root=N/f'repairs/train/T4/seed-{seed}';mf=root/'manifest.json';ef=root/'execution.npz'
        audit=N/f'replay-audits/T4-{seed}.json';a=read(audit);m=read(mf)
        need(a['original_success'] is m['success_original'] is False and a['error']==0 and m['split']=='train' and
             m['task']=='T4' and m['seed']==seed and m['horizon']==516 and m['prefix_actions']==a['cut'],
             'not the audited failed TRAIN replay')
        for name in ('manifest.json','execution.npz'): need(sha(root/name)==a['files_sha256'][name],'changed audited replay')
        with np.load(ef,allow_pickle=False) as z:
            state=z['states'];diag=z['diagnostics'];stages=z['stages'];targets=z['simulator_targets']
            travel=np.array([json.loads(c)['progress'] for c in z['fixture_context']])
        cut=m['prefix_actions'];rej=int(np.flatnonzero(np.char.startswith(stages,'drawer_rejected'))[0])
        pre=np.flatnonzero(stages=='drawer_followup_pregrasp')
        need(np.all(diag[cut:rej+1,0]==1) and np.allclose(targets[cut:rej+1,14:],[-.045,.045,-.045,.045]),
             'approach not commanded open at +/-45mm')
        # Full measured-arm FK check, independent of finger aperture.
        fk_errors=[]
        for t in range(cut,rej+1):
            g.r.fk(g.config(state[t],.045));fk_errors.append(float(np.linalg.norm(g.r.pose('left').translation-diag[t,1:4])))
        need(max(fk_errors)<1e-6,'measured TCP not reproduced by recorded arm states')
        picks=sorted(set([cut,rej,int(pre[0]),int(pre[-1]),*range(int(pre[0]),rej,3)]))
        witness=[]
        for t in picks:
            g.obstacles(travel[t]); aps=[]
            for aperture in APERTURES:
                q=g.config(state[t],aperture)
                aps.append(dict(proxy_aperture_m=aperture,hits_1mm=g.hits(q)))
            witness.append(dict(frame=t,stage=str(stages[t]),measured_drawer_travel_m=float(travel[t]),aperture_proxies=aps))
        results.append(dict(seed=seed,task='T4',audit_sha256=sha(audit),manifest_sha256=sha(mf),execution_sha256=sha(ef),
            cut=cut,rejection_frame=rej,measured_start_travel_m=float(travel[cut]),measured_rejection_travel_m=float(travel[rej]),
            approach_regression_m=float(travel[cut]-travel[rej]),measured_min_post_takeover_travel_m=float(travel[cut:].min()),
            actual_stop=m['recovery_witnesses'],fk_max_error_m=max(fk_errors),measured_arms_proxy_fingers=witness,
            unchanged_prior_candidate=candidate(g,state,diag,travel,cut)))
        print('CPU_T4_WITNESS',seed,results[-1]['approach_regression_m'],results[-1]['unchanged_prior_candidate']['nominal_path_clear_1mm'],flush=True)
    result=dict(kind='TRAIN-only-measured-arm-proxy-finger-static-geometry-v1',script_sha256=sha(Path(__file__)),train_only=True,
        no_physics_executed=True,new_training_rows=0,
        proxy='Finger positions are absent from observation.state: +/-45mm is COMMAND not measured. Sensitivity 35/40/45/50mm; right fingers fixed command, not checked.',
        model='Authored convex meshes; each halfspace inflated1mm (2mm marked). Drawer travel measured, rigid translation -x; sampled path, not swept collision or PhysX cooked geometry.',
        limits=['No actual contact forces or contact actors: intersections are proxy hypotheses, not actual collision proof.',
                'Only left gripper fingers/palm/camera vs nine top-drawer shapes; arm/cabinet and dynamics not covered.',
                'No actual fingertip aperture measurement; passing sampled proxy does not prove real grasp, force closure or success.'],
        inputs={'prior_method_sha256':sha(E/'followup/train-diagnostics/latest-r3-grasp.py'),
                'scene_sha256':sha(paths.ROOT/'environments/T04.usd'),'kinematics_sha256':sha(paths.ROOT/'scripts/kinematics.py')},cases=results)
    with (O/'witness.json').open('x') as f: json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)

if __name__=='__main__': run()
