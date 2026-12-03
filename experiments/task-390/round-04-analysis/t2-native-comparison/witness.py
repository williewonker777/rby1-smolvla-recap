"""Independent T2 cross-task confirmation of the recorded failed grasp signature."""

from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"t1-native-empty-grasp"))
from aperture import A, E, REGISTRATION, tree, sha, load, need
from native_clock import remaining_windows

RECEIPT="725812691253e81f55b016f3c86e11e51d50f8cadd2b1e88e28784db78e0aee7"


def material():
    from kinematics import build_rby, RBY, __file__ as ksource
    from rby1_format import NAMES, FINGER_OPEN_M
    need(NAMES[15]=="left_gripper_0" and FINGER_OPEN_M==.045,"not original control mapping")
    f=A/"receipts/T2.json"
    need(sha(f)==RECEIPT and sha(A/"registration.json")==REGISTRATION,"sealed T2/registration drift")
    reg,rec=load(A/"registration.json"),load(f)
    need(rec["task"]=="T2" and rec["registration_sha256"]==REGISTRATION
         and [r["seed"] for r in rec["episodes"]]==reg["seed_population"]["T2"],"not full metered T2 TRAIN")
    kin=build_rby()
    outputs=[]
    for r in rec["episodes"]:
        p=Path(r["episode_dir"])
        m=load(p/"manifest.json")
        e=p/"execution.npz"
        need(tree(p)==r["artifact_tree_sha256"] and sha(e)==r["execution_sha256"]
             and sha(p/"manifest.json")==r["manifest_sha256"] and m["policy"]==reg["behavior_policy"]
             and m["success_original"] is r["original_success"] and m["task"]=="T2" and m["split"]=="train"
             and m["n_action_steps"]==50 and m["fps"]==15,"not same archived episode")
        with np.load(e,allow_pickle=False) as a:
            q,c=a["states"],a["actions"]
            x=[]
            for v in q:
                kin.fk(kin.q_from_dict(dict(zip(NAMES[:14],v[:14],strict=True))))
                x.append(kin.pose("left").translation.tolist())
            xyz=np.asarray(x)
            w=remaining_windows(100,c[:,15],xyz)
            need(not (c[90:101,15] > .5).any(), "not a sustained closed-command case")
            left_camera,=sorted((p/"dataset/videos/observation.images.left").rglob("*.mp4"))
            front_camera,=sorted((p/"dataset/videos/observation.images.front").rglob("*.mp4"))
            outputs.append(dict(seed=r["seed"],horizon=m["horizon"],actions=r["actions"],original_success=r["original_success"],
                step=100, camera_times=a["camera_times"][100].tolist(), left_measured_mm=float(q[100,15])*45,
                native_retreat_robot_windows=sum(i["sufficient_for_tcp_only"] for i in w),
                native_max_closed_retreat_mm=max((i["rise_m"]*1000 for i in w),default=None),
                two_original_cameras={k:dict(path=str(x.relative_to(E)),sha256=sha(x)) for k,x in
                                      (("front",front_camera),("left",left_camera))},
                execution_sha256=sha(e)))
    good=[r["left_measured_mm"] for r in outputs if r["original_success"]]
    bad=[r["left_measured_mm"] for r in outputs if not r["original_success"]]
    need(len(good)==2 and len(bad)==3 and max(bad)<min(good),"previously observed physical signature drift")
    return dict(kind="round04-train-t2-native-left-opening-replication-v1",t2_receipt_sha256=RECEIPT,
                kinematic_source_sha256=sha(Path(ksource)),robot_model_sha256=sha(Path(RBY)),real_cases=outputs,
                original_successful_mm_span=[min(good),max(good)],original_failed_mm_span=[min(bad),max(bad)],
                one_fixed_probe_selected_after_t1=True, independent_task_real_comparison=True,
                not_predictor_calibration=True,no_new_trial=True,simulator_run=False,used_evaluation_data=False,
                note="T2 shares the measured signature. It does not yet certify actual object lift, safety or correction success, or select a separate T2 pilot.")


def sheet(rows):
    import av
    from PIL import Image,ImageDraw
    canvas=Image.new("RGB",(265*len(rows),425),(17,24,32))
    draw=ImageDraw.Draw(canvas)
    for j,row in enumerate(rows):
        draw.text((j*265+5,4),f"T2 {row['seed']} t100 {'succeeds' if row['original_success'] else 'fails'}",fill="white")
        for view,y in (("front",25),("left",180)):
            file=E/row["two_original_cameras"][view]["path"]
            with av.open(str(file)) as container:
                for k,a in enumerate(container.decode(video=0)):
                    if k==100:
                        tile=a.to_image()
                        tile.thumbnail((259,151 if view=="front" else 240))
                        canvas.paste(tile,(j*265+(265-tile.width)//2,y))
                        break
                else:
                    raise ValueError("missing genuine source frame")
    dest=HERE/"native-100.jpg"
    with dest.open("xb") as f:
        canvas.save(f,"JPEG",quality=91)
    return sha(dest)


if __name__=="__main__":
    b=material()
    b["source_video_sheet_sha256"]=sheet(b["real_cases"])
    dest=Path(sys.argv[1])
    with dest.open("x") as f:
        f.write(json.dumps(b,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("Original measured mm success",b["original_successful_mm_span"],"failed",b["original_failed_mm_span"])
    print("Robot-only qualifying windows",[(r["seed"],r["native_retreat_robot_windows"]) for r in b["real_cases"]])
    print("Evidence",sha(dest))
