"""Read-only actual TRAIN/FK/static-scene screening; no simulator import or launch."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
E = DIAG.parents[1]
W = E.parents[1]/"workspaces/task-387-rby1-smolvla-recap"
P = W/"lightwheel_rby1_transfer"
sys.path[:0] = [str(P/"scripts"), str(P/"vla_lab/scripts"), str(P/"usd_deps")]
PARENT = E/"round-03-acquisition/autonomous/train/T6/seed-4038"
CHILD = E/"round-03-repairs/repairs/train/T6/seed-4038"
AUDIT = E/"round-03-repairs/audits/T6-4038.json"
OLD = E/"followup/code/iter_recap_appliance_followup.py"
EVIDENCE = DIAG/"evidence.json"
KNOB = "/World/Scene/stovetop_front_group_1/Stovetop031_knob_center"
SEED, CUT, HORIZON = 4038, 150, 428


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def need(ok, why):
    if not ok: raise ValueError(why)


def old_module():
    spec = importlib.util.spec_from_file_location("unchanged_t6_partial_slip", OLD)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def exact_inputs():
    need(sha(EVIDENCE)=="5cb33e56129c12a1312e3faeda7f103535d4ba079a0e2b4197c3bd71aceefdb5", "analysis input changed")
    a=load(AUDIT);m=load(PARENT/"manifest.json");c=load(CHILD/"manifest.json");d=load(EVIDENCE)
    need(a in load(E/"round-03-repairs/repair-index.json")["records"] and a["cut"] is None
         and a["teacher_actions"]==0 and a["error"]==0 and a["original_success"] is False
         and a["disposition"]=="excluded_no_takeover" and a["parent"]==str(PARENT) and a["child"]==str(CHILD),
         "not exact independently audited no-takeover parent")
    need(m["task"]==c["task"]=="T6" and m["seed"]==c["seed"]==SEED and m["split"]==c["split"]=="train"
         and m["horizon"]==c["horizon"]==HORIZON and m["fps"]==15 and m["n_action_steps"]==50
         and m["success_original"] is c["success_original"] is False
         and c["parent_execution_sha256"]==sha(PARENT/"execution.npz")==d["current_no_takeover"]["parent_execution_sha256"]
         and c["parent_manifest_sha256"]==sha(PARENT/"manifest.json")
         and a["files_sha256"]["execution.npz"]==sha(CHILD/"execution.npz")==d["current_no_takeover"]["child_execution_sha256"],
         "TRAIN source/provenance changed")
    with np.load(PARENT/"execution.npz",allow_pickle=False) as q,np.load(CHILD/"execution.npz",allow_pickle=False) as z:
        need(all(np.array_equal(q[k],z[k]) for k in ("states","actions","simulator_targets","camera_times"))
             and not z["controller"].any(), "not original exact full control history")
        arrays={k:z[k].copy() for k in z.files}
    ctx=[json.loads(v)for v in arrays["fixture_context"]]
    h=arrays["diagnostics"]; progress=np.array([v["progress"]for v in ctx])
    need(len(h)==HORIZON and h.shape[1]==13 and np.isfinite(h).all() and np.isfinite(progress).all(),"incomplete trace")
    last=h[CUT-12:CUT+1];pr=progress[CUT-12:CUT+1]
    need(CUT%50==0 and np.all(last[:,0]==1) and np.max(np.abs(pr))<.01
         and np.ptp(pr)<.005 and np.argmax(progress[:CUT+1])==78 and progress[78]>.35
         and h[78,0]==0 and h[78,12]<.08 and progress[95]<=.01 and HORIZON-CUT==278,
         "missing causal closed-turn/full-release/open-stable pre-state")
    need(old_module().failure_evidence(list(h[:CUT+1]),ctx[:CUT+1],"T6") is None,
         "old partial-slip applicability unexpectedly changed")
    point=next(x for x in d["native_grid_points"]if x["pre_action_index"]==CUT)
    need(point["knob_progress"]==progress[CUT] and np.array_equal(point["tcp"],h[CUT,1:4])
         and np.array_equal(point["knob_center"],h[CUT,4:7]),"published actual-state attestation differs")
    return arrays,ctx,m


def frame(approach, close):
    z=-approach/np.linalg.norm(approach);x=close-np.dot(close,z)*z;x/=np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))


def static_screen():
    """One fixed legacy plan, no pose selection or fitting from any evaluation."""
    import pinocchio as pin
    from kinematics import build_rby,solve_arm,world,se3,READY
    from pxr import Usd,UsdGeom,UsdPhysics
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    arrays,ctx,m=exact_inputs();h=arrays["diagnostics"]
    scene=P/"environments/T06.usd";need(sha(scene)==m["scene_sha256"],"scene changed")
    stage=Usd.Stage.Open(str(scene));meta=load(P/"environments/T06.json")
    base=np.asarray(meta["robot_base_world"]);yaw=meta["robot_yaw_rad"]
    rz=pin.exp3(np.array([0.,0.,yaw]))
    obstacles=[]
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/World/Scene/stovetop_front_group_1/") and prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            pts=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
            t=world(prim);points=(pts@t.rotation.T+t.translation-base)@rz
            obstacles.append((str(prim.GetPath()),points,ConvexHull(points).equations))
    need(obstacles,"no authored stove colliders")
    target=[points for name,points,_ in obstacles if name.startswith(KNOB+"/")]
    need(len(target)==2,"unknown knob shape map")
    cloud=np.concatenate(target);knob=np.r_[(cloud.min(0)[:2]+cloud.max(0)[:2])/2,cloud.max(0)[2]]
    knob_error=float(np.linalg.norm(knob-h[CUT,4:7]))
    joint=stage.GetPrimAtPath(KNOB+"/knob_center_joint");j=UsdPhysics.Joint(joint)
    b0=stage.GetPrimAtPath(str(j.GetBody0Rel().GetTargets()[0]))
    anchor=world(b0)*se3(j.GetLocalPos0Attr().Get(),j.GetLocalRot0Attr().Get())
    axis=(anchor.rotation@np.eye(3)["XYZ".index(joint.GetAttribute("physics:axis").Get())])@rz
    r=build_rby();q=r.q_from_dict(dict(zip([f"{side}_arm_{i}"for side in ("right","left")for i in range(7)],arrays["states"][CUT,:14])))
    qids=[r.model.joints[r.model.getJointId(j)].idx_q for j in ("gripper_finger_l1","gripper_finger_l2")]
    q[qids]=[-.045,.045];r.fk(q);start=r.pose("left")
    fk_error=float(np.linalg.norm(start.translation-h[CUT,1:4]))
    need(fk_error<1e-6,"actual recorded TCP does not match measured arm model")
    r.fk(r.q_from_dict(READY));home=r.pose("left");r.fk(q)
    orientation=min((frame(np.array([0.,0.,-1.]),np.array([0.,s,0.])) for s in (1.,-1.)),
                    key=lambda rot:np.linalg.norm(pin.log3(start.rotation.T@rot)))
    grip=h[CUT,4:7]+[0.,0.,.019]
    # Exact legacy reattempt outline; fixed before geometry results, no alternatives.
    poses=[("clear",start.translation+[0.,0.,.07],start.rotation,.10,.9,1.),
           ("approach",grip+[0.,0.,.10],orientation,.12,.9,1.),
           ("pregrasp",grip,orientation,.05,.9,1.5)]
    shapes=[]
    for link,tail in (("ee_finger_l1","collisions/finger_mesh"),("ee_finger_l2","collisions/finger_mesh"),
                      ("ee_left","collision_hull_body"),("ee_left","collision_hull_camera")):
        body="/RBY1/left_gripper/"+link;prim=r.stage.GetPrimAtPath(body+"/"+tail)
        t=world(prim);b=world(r.stage.GetPrimAtPath(body));pts=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        local=(pts@t.rotation.T+t.translation-b.translation)@b.rotation
        shapes.append((link+"/"+tail,body,local))
    def hits(config,opening):
        config=config.copy();config[qids]=[-opening,opening];r.fk(config);out=[]
        for name,body,local in shapes:
            t=r.pose(body);pts=local@t.rotation.T+t.translation;A=None
            for collider,obs,B in obstacles:
                if np.any(pts.max(0)+.004<obs.min(0))or np.any(obs.max(0)+.004<pts.min(0)):continue
                if A is None:A=ConvexHull(pts).equations
                C=np.vstack((A,B));res=linprog(np.zeros(3),A_ub=C[:,:3],b_ub=-C[:,3]+.002,
                                             bounds=[(None,None)]*3,method="highs")
                need(res.status in (0,2),"unknown geometry solver result")
                if res.success:out.append([name,collider])
        return out
    rows=[];at=start;max_counts=4 # same .3 sec open -> 4 actions, not a physical count here
    all_q=[]
    for name,position,rotation,speed,wspeed,settle in poses:
        n=max(1,int(math.ceil(max(np.linalg.norm(position-at.translation)/speed,np.linalg.norm(pin.log3(at.rotation.T@rotation))/wspeed)*15)))
        max_counts+=n+int(settle*15)
        twist=pin.log3(at.rotation.T@rotation)
        for i in range(1,n+1):
            u=i/n;u=u*u*(3-2*u)
            target=pin.SE3(at.rotation@pin.exp3(twist*u),at.translation+u*(position-at.translation))
            q,ep,er=solve_arm(r,"left",target,q,max_iters=250);all_q.append(q.copy())
            rows.append(dict(stage=name,step=i,position_error_m=ep,rotation_error_rad=er,
                             proxy_open_45mm_hits=hits(q,.045)))
        at=pin.SE3(rotation,position)
    end_samples=[dict(opening_m=o,hits=hits(q,o))for o in (.045,.040,.035,.025,.015,.005,0.)]
    # Conservative ceiling of source generator counts along the rest of its
    # declared waypoints; not a physical success/time upper bound.
    target_rotation=pin.exp3(np.array([0.,0.,.9]))@orientation
    remaining=15+max(1,math.ceil(.9/.6*15))+15+12+math.ceil(.1/.12*15)+15
    remaining+=max(1,math.ceil(max(np.linalg.norm(home.translation-(grip+[0.,0.,.10]))/.15,
                                  np.linalg.norm(pin.log3(target_rotation.T@home.rotation))/.9)*15))+15
    return dict(kind="t6-4038-150-one-fixed-legacy-path-static-screen-v1",new_physical_rollouts=0,
        evidence_sha256=sha(EVIDENCE),script_sha256=sha(Path(__file__)),source_sha256={str(p):sha(p)for p in
           (P/"vla_lab/scripts/oracle.py",P/"vla_lab/scripts/sim_env.py",P/"scripts/kinematics.py",OLD,scene,AUDIT)},
        task="T6",seed=SEED,cut=CUT,horizon=HORIZON,knob_authored_center_robot_m=knob.tolist(),
        measured_knob_center_robot_m=h[CUT,4:7].tolist(),authored_vs_measured_center_error_m=knob_error,
        authored_joint_axis_robot=axis.tolist(),recorded_arm_FK_error_m=fk_error,
        geometry_scope="left fingers,palm,camera vs authored stove subtree; +/-45mm proxy only; sampled ideal IK, no dynamics",
        fixed_legacy_pose="vertical nearest of +Y/-Y at real arm orientation; knob+19mm; no pose search",
        full_release_is_not_old_partial_slip=True,exact_remaining_actions=HORIZON-CUT,
        previous_partial_slip_actual_teacher_actions=199,clear_approach_pregrasp_nominal_max_counts=max_counts,
        remaining_declared_generator_count_estimate=remaining,total_declared_generator_count_estimate=max_counts+remaining,
        sampled_poses=rows,closing_samples=end_samples,
        no_selected_pose_physically_verified=True,launch_authorized=False)


if __name__=="__main__":
    result=static_screen()
    out=HERE/"static-screen.json"
    with out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print("CPU_STATIC_ONLY",result["authored_vs_measured_center_error_m"],result["recorded_arm_FK_error_m"],
          "sampled hits",sum(bool(r["proxy_open_45mm_hits"])for r in result["sampled_poses"]),
          "sampled poses",len(result["sampled_poses"]),"generator estimate",result["total_declared_generator_count_estimate"],
          "remaining",result["exact_remaining_actions"])
