"""A real first-native-clock timing screen; never predicts a physical outcome."""

import json
from pathlib import Path
import sys

import numpy as np

from aperture import CLOCK, E, HERE, A, T1_SHA, TASK, PREVIOUS, FORM, load, need, sha


BEFORE = (50, 100, 150, 200)
KIN_PROOF = "37c520e977af696d63b56d748524f36e57836bff4ebd45eae767c77d0488d7b9"
RECIPE = E/"code/train-lib/iter_recap_repair.py"


def remaining_windows(native, left_commands, tcp):
    """Replay collector observes previous actual grip command, not today's action."""
    need(native%CLOCK==0 and 0<native<len(tcp) and tcp.shape==(len(left_commands),3),
         "not the original native observation")
    result = []
    for w in range(8,min(50,native-1)+1):
        lo=native-w
        if np.any(left_commands[lo-1:native] > .5):
            continue
        result.append(dict(span=w,first_observation=lo,latest_observation=native,
                           rise_m=float(tcp[native,2]-tcp[lo,2]),
                           sufficient_for_tcp_only=bool(tcp[native,2]-tcp[lo,2]>.04)))
    return result


def material():
    from kinematics import build_rby, RBY, __file__ as kin_source
    from rby1_format import NAMES
    need(sha(HERE/"proof.json")==KIN_PROOF and sha(TASK)==T1_SHA,"T1 custody drift")
    kinematic = build_rby()

    def tcp_rows(q):
        out=[]
        for v in q:
            kinematic.fk(kinematic.q_from_dict(dict(zip(NAMES[:14],v[:14],strict=True))))
            out.append(kinematic.pose("left").translation.tolist())
        return np.asarray(out)

    # Validate the actual path reconstruction against measured same-task archives.
    reference=[]
    for r in load(PREVIOUS)["records"]:
        if r["task"]!="T1" or not r["actor_positive_eligible"]:
            continue
        n=r["cut"]+1
        f=Path(r["child"])/"execution.npz"
        need(sha(f)==r["files_sha256"]["execution.npz"],"reference live TCP telemetry drift")
        with np.load(f,allow_pickle=False) as z:
            xyz=tcp_rows(z["states"][:n])
            original=z["diagnostics"][:n,1:4]
            need(np.array_equal(xyz,original),"archive may not recover real TCP coordinates")
        reference.append(dict(seed=r["seed"],verified_pre_and_at_handoff=n,max_reconstruction_error_m=0.,
                              source_sha256=sha(f),actual_teacher_controls=r["teacher_actions"]))
    need(len(reference)==2 and sum(r["verified_pre_and_at_handoff"] for r in reference)==145,
         "two independent live T1 references required")
    root=A/"autonomous/train/T1/seed-4040"
    s=load(TASK)["episodes"][0]
    f=root/"execution.npz"
    need(sha(f)==s["execution_sha256"] and s["original_success"] is False,"not designated physical failure")
    with np.load(f,allow_pickle=False) as z:
        xyz=tcp_rows(z["states"])
        windows=[remaining_windows(t,z["actions"][:,15],xyz) for t in BEFORE]
        m=load(root/"manifest.json")
        remaining=m["horizon"]-100
        opt=[dict(native=t,left_tcp_robot_xyz=xyz[t].tolist(),
                  suitable_robot_only_window_count=sum(v["sufficient_for_tcp_only"] for v in w),
                  closed_robot_only_window_count=len(w),
                  max_rise_m=max((v["rise_m"] for v in w),default=None),windows=w) for t,w in zip(BEFORE,windows,strict=True)]
    need([b["suitable_robot_only_window_count"] for b in opt]==[0,40,0,0]
         and remaining==442, "wrong measured native traffic")
    return dict(
        kind="round04-t1-only-train-repair-clock-kinematic-attestation-v1", seed=4040, task="T1",
        training_only=True, official_evaluation_use=False, authorization=False, performed_new_replay=False,
        original_task_receipt_sha256=T1_SHA, t1_trajectory_sha256=sha(f),
        source_sha256={str(q):sha(q) for q in (Path(kin_source),Path(RBY),FORM,RECIPE)},
        historical_independent_physical_tcp_proof=reference,native_observations=opt,
        t100_remaining_controls=remaining, t100_only_qualified_robot_part=True,
        object_and_distance_conditions_unavailable_offline=True,
        real_trial_requires="exact raw prefix plus live same old stock object-height/TCP-distance+closed retreat evidence at t100; stop if absent; no early/late/synthetic takeover",
    )


if __name__=="__main__":
    d=material()
    out=Path(sys.argv[1])
    with out.open("x") as f:
        f.write(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("Verified robot-side native timing", [b["suitable_robot_only_window_count"] for b in d["native_observations"]],
          "SHA",sha(out))
