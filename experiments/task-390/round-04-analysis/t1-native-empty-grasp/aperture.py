"""Read all five sealed real TRAIN T1 rows at the fixed 50-control clock."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
A = E / "round-04-acquisition"
TASK = A / "receipts/T1.json"
T1_SHA = "873c920fae32257e11751ce2e25b6726edffe966c78cebd8995074ae4fc9573c"
PREVIOUS = E / "round-03-repairs/repair-index.json"
REGISTRATION = "20c15aab924d07bca24f2e2ccf96f71cc39512928aefb4549a1f3da23e6d480e"
OLD_INDEX = "a60277ef32a53741f67ffe84c8306561162103aeb2382039c035485aa98d08a5"
CLOCK = 50
VIEWS = ("front", "left")
VISUAL_FRAMES = (50,100,150,200)
SUBJECTS = (4040,4041,4042,4043,4044)
SELECTED = (50,100,150,200,250)
FORM = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer/scripts/rby1_format.py"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def tree(folder):
    files = {str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def observations(s,a,t,opening_full_m):
    need(s.ndim==2 and s.shape==a.shape and s.shape[0]>250 and s.shape[1]==16
         and t.shape==(s.shape[0],3) and all(np.isfinite(x).all() for x in (s,a,t))
         and (np.diff(t,axis=0)>=0).all(),"invalid actual state/action/time")
    lift = s[:,15].astype("float64")*1000.*opening_full_m
    gripper = a[:,15]>.5
    frames = []
    for native in SELECTED:
        bad_prev = sum(gripper[native-10:native])
        frames.append(dict(frame=native, camera_times_sec=t[native].tolist(),
                           measured_mean_left_finger_displacement_mm=float(lift[native]),
                           left_policy_raw=float(a[native,15]),
                           left_open_command=bool(gripper[native]),prior10_open_commands=int(bad_prev),
                           prior10_measured_mm_min=float(lift[native-10:native].min()),
                           prior10_measured_mm_max=float(lift[native-10:native].max())))
    return dict(native=frames, first_left_close_command=int(np.flatnonzero(~gripper)[0]),
                first_near_closed_0p5mm=int(near[0]) if len(near:=np.flatnonzero(lift<.5)) else None,
                sustained_80_to_169_mm=[float(lift[80:170].min()),float(lift[80:170].max())])


def material():
    import rby1_format as R
    need(Path(R.__file__)==FORM and R.NAMES[15]=="left_gripper_0" and R.FPS==15
         and R.FINGER_OPEN_M==.045,"unsupported raw mapping")
    need(sha(TASK)==T1_SHA and sha(A/"registration.json")==REGISTRATION and sha(PREVIOUS)==OLD_INDEX,
         "not the registered immutable TRAIN artifacts")
    task,reg,index = load(TASK),load(A/"registration.json"),load(PREVIOUS)
    need(task["registration_sha256"]==REGISTRATION and [e["seed"] for e in task["episodes"]]==list(SUBJECTS)
         and task["task"]=="T1","not all five actual sealed TRAIN trials")
    rows = {}
    for e in task["episodes"]:
        root = Path(e["episode_dir"])
        n = e["actions"]
        src = root/"execution.npz"
        mf = root/"manifest.json"
        m = load(mf)
        need(root.parent==A/"autonomous/train/T1" and src.is_file() and sha(src)==e["execution_sha256"]
             and sha(mf)==e["manifest_sha256"] and tree(root)==e["artifact_tree_sha256"]
             and m["split"]=="train" and m["train_eligible"] is True
             and m["task"]=="T1" and m["policy"]==reg["behavior_policy"]
             and m["success_original"] is e["original_success"]
             and m["action_names"]==R.NAMES and m["n_action_steps"]==CLOCK
             and m["fps"]==R.FPS and m["executed_actions"]==n,
             "material or action clock mismatch")
        vpaths = {v:sorted((root/"dataset/videos"/f"observation.images.{v}").rglob("*.mp4"))
                  for v in ("front","left","right")}
        need(all(len(v)==1 for v in vpaths.values()),"missing original camera")
        with np.load(src,allow_pickle=False) as z:
            mstate = observations(z["states"], z["actions"], z["camera_times"],R.FINGER_OPEN_M)
        rows[e["seed"]] = dict(
            **mstate, original_success=m["success_original"], controls=n,
            immutable_episode=e["artifact_tree_sha256"],execution_sha256=sha(src),
            video_sha256={v:sha(p[0]) for v,p in vpaths.items()},
        )
    need(len(rows)==5 and [s for s,r in rows.items() if r["original_success"] is False]==[4040],
         "not the sealed comparison")
    history = []
    for r in index["records"]:
        if r["task"]!="T1" or not r["actor_positive_eligible"]:
            continue
        c,p=map(Path,(r["child"],r["parent"]))
        e,m=load(c/"manifest.json"),load(p/"manifest.json")
        need(e["split"]==m["split"]=="train" and e["success_original"] is True
             and m["success_original"] is False and e["prefix_actions"]==r["cut"]
             and e["no_reset_after_takeover"] is True and r["error"]==0.
             and r["files_sha256"]["execution.npz"]==sha(c/"execution.npz"),
             "not an earlier physical recovery")
        history.append(dict(seed=r["seed"],actual_take_over=r["cut"],actual_teacher_controls=r["teacher_actions"]))
    need(len(history)==2,"previous same-task repair availability drift")
    native100={s:next(x for x in r["native"] if x["frame"]==100) for s,r in rows.items()}
    return dict(
        kind="sealed-r5-train-real-native-observation-t1-witness-v1",t1_task_receipt_sha256=T1_SHA,
        calibration_report=False,trial_registered=False,new_robot_episode=False,finger_mapping_source_sha256=sha(FORM),
        no_evaluation_data=True,no_optimizer=True,rows=rows,primary_frame=100,
        t100_failed_mean_finger_mm=native100[4040]["measured_mean_left_finger_displacement_mm"],
        t100_known_success_mean_finger_span_mm=[min(r["measured_mean_left_finger_displacement_mm"] for s,r in native100.items() if s!=4040),
                                                 max(r["measured_mean_left_finger_displacement_mm"] for s,r in native100.items() if s!=4040)],
        true_native_observation_before_failed_reopen=True,remaining_original_horizon_at_t100=rows[4040]["controls"]-100,
        verified_prior_successful_t1_timing=history,
        limitation="One original failure and four local positive controls; actual object pose/height, contact and live empty-retreat predicate are not inferred from opening. No pilot, exact safe entry or outcome claim.",
    )


def tiles():
    import av
    from PIL import Image,ImageDraw
    im = Image.new("RGB",(4*310,4*245),(17,24,32))
    draw=ImageDraw.Draw(im)
    for ri,(seed,view) in enumerate(((4040,"front"),(4040,"left"),(4041,"front"),(4041,"left"))):
        folder=A/"autonomous/train/T1"/f"seed-{seed}/dataset/videos"/f"observation.images.{view}"
        f,=folder.rglob("*.mp4")
        found=0
        with av.open(str(f)) as container:
            for j,frame in enumerate(container.decode(video=0)):
                if j not in VISUAL_FRAMES:
                    continue
                k=VISUAL_FRAMES.index(j)
                tile=frame.to_image()
                tile.thumbnail((306,218))
                px,py=k*310,ri*245
                draw.text((px+6,py+4),f"T1 {seed} {view} t={j} ({'failed' if seed==4040 else 'succeeded'})",fill="white")
                im.paste(tile,(px+(310-tile.width)//2,py+22))
                found+=1
                if found==len(VISUAL_FRAMES):
                    break
        need(found==len(VISUAL_FRAMES),"missing actual captured frame")
    target=HERE/"t1-native-observations.jpg"
    with target.open("xb") as f:
        im.save(f,"JPEG",quality=91)
    return target


if __name__=="__main__":
    d=material()
    img=tiles()
    d["paired_camera_contact_sheet_sha256"]=sha(img)
    path=Path(sys.argv[1])
    with path.open("x") as f:
        f.write(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("T1 real native t100",d["t100_failed_mean_finger_mm"],d["t100_known_success_mean_finger_span_mm"],
          "remaining",d["remaining_original_horizon_at_t100"],"evidence",sha(path))
