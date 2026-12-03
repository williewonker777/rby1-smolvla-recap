"""Locate teacher gripper switches not learned by R5, without viewing evaluation."""

from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
O = HERE.parent
E = O.parent
P = O / "r5-recovery-clock"
FILES = {
    P/"cases.json": "c0c94fb8a3de6f2bb02d9f2da015787f856b592944edc7f7769399a3de93ce94",
    P/"cpu-actions.npz": "9721c0e708559d56a69bfe151813168edc901878109825c3d30c59b1c8179571",
    P/"results.json": "308117eb9bc0082b14e0643f4026dbbff9619ffd0c421f8b69e1fa2ca74b4ee7",
    P/"audit.json": "2a7ea675f0e60fdf906d4f3e4c58df42978e870408988483e253b83d2cce7320",
    E/"round-03-repairs/repair-index.json": "a60277ef32a53741f67ffe84c8306561162103aeb2382039c035485aa98d08a5",
}
MODELS = ("R4","R5")
PTS = ("at_fork","preceding_50_grid")
HANDS = ("right","left")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def split(a,b,c):
    """Report changed and preserved target strata by hand, using the simulator's gate."""
    need(a.shape==b.shape==c.shape and a.ndim==2 and a.shape[1]==16
         and 0<a.shape[0]<=50 and all(np.isfinite(z).all() for z in (a,b,c)), "bad physical action arrays")
    out = {}
    for i,j in enumerate(HANDS,14):
        x,y,z=[f[:,i]>.5 for f in (a,b,c)]
        change=y!=z
        miss=x!=z
        need(np.array_equal(miss[change],x[change]==y[change]), "changed binary target invariant")
        out[j] = dict(
            changed_controls=int(change.sum()),
            teacher_switch_misses=int((change&miss).sum()),
            unchanged_controls=int((~change).sum()),
            teacher_unchanged_misses=int((~change&miss).sum()),
            original_0_teacher_1=int((~y&z).sum()),
            original_1_teacher_0=int((y&~z).sum()),
            missed_0_to_1=int((~y&z&miss).sum()),
            missed_1_to_0=int((y&~z&miss).sum()),
        )
    return out


def resolution(a,b):
    """Pair miss deltas without treating seed predictions as independent controls."""
    better=worse=tied=0
    for key in a:
        if a[key]==b[key]:
            tied+=1
        elif a[key]>b[key]:
            better+=1
        else:
            worse+=1
    return dict(R5_fewer_switch_misses=better,R5_more_switch_misses=worse,
                tied=tied, families_eligible=len(a))


def material():
    need(all(sha(p)==h for p,h in FILES.items()), "archived physical/CPU lineage drift")
    reg, rows, independent, index = (load(p) for p in
        (P/"cases.json",P/"results.json",P/"audit.json",E/"round-03-repairs/repair-index.json"))
    need(rows["actor_updates"]==0 and rows["policy_eval_used"] is False
         and independent["verified"] is True and independent["generalization_claim"] is False
         and index["complete"] is True and index["evaluation_use"] is False, "non-TRAIN action record")
    raw = {(r["task"],r["seed"]):r for r in index["records"] if r["actor_positive_eligible"]}
    recorded = {(r["task"],r["seed"],r["policy"],r["point"],r["noise_seed"]):r for r in rows["cases"]}
    need(len(recorded)==len(rows["cases"])==184 and len(raw)==len(reg["forks"])==23, "incomplete predictive set")
    global_totals = defaultdict(Counter)
    by_task = defaultdict(Counter)
    counts, cdiff, custody, evidence = defaultdict(set), defaultdict(Counter), {}, []
    with np.load(P/"cpu-actions.npz",allow_pickle=False) as predictions:
        for f in reg["forks"]:
            task,s,cut,prior = f["task"],f["seed"],f["frame"],f["preceding_50_grid"]
            source=raw.pop((task,s))
            p,c=Path(f["parent"]),Path(f["child"])
            need(source["cut"]==cut and source["parent"]==str(p) and source["child"]==str(c)
                 and source["original_success"] is True and source["error"]==0.
                 and source["verified_only_for_train"] is True and source["evaluation_use"] is False
                 and 0<cut-prior<50 and prior%50==0, "not genuine TRAIN recovery clock lineage")
            for file in (p/"manifest.json",p/"execution.npz",c/"manifest.json",c/"execution.npz"):
                checksum=sha(file)
                need(f["input_sha256"][str(file)]==checksum, "source material drift")
                custody[str(file.relative_to(E))]=checksum
            pm,cm=load(p/"manifest.json"),load(c/"manifest.json")
            need(pm["split"]==cm["split"]=="train" and pm["success_original"] is False
                 and cm["success_original"] is True and cm["correction_verified"] is True
                 and cm["no_reset_after_takeover"] is True and pm["n_action_steps"]==cm["n_action_steps"]==50
                 and pm["action_names"][14:]==cm["action_names"][14:]==["right_gripper_0","left_gripper_0"],
                 "cannot identify each physical hand")
            with np.load(p/"execution.npz",allow_pickle=False) as a, np.load(c/"execution.npz",allow_pickle=False) as b:
                past,teacher=a["actions"],b["actions"]
                need(np.array_equal(past[:cut],teacher[:cut]) and (b["controller"][cut:]==1).all(),
                     "missing exact teacher suffix")
            for point in PTS:
                origin = cut if point=="at_fork" else prior
                offset, count = cut-origin,50-(cut-origin)
                # Teacher controls before the forecast ends, never count original
                # carried commands as if the teacher had already intervened.
                y,z=past[cut:cut+count],teacher[cut:cut+count]
                for i,model in enumerate(MODELS):
                    key=f"{model}_positive_{task}_{s}_{point}"
                    array=predictions[key]
                    need(array.shape==(2,50,16),"wrong recorded forecast")
                    for j,seed in enumerate(reg["noise_seeds"]):
                        pred=array[j]
                        met=recorded.pop((task,s,model,point,seed))
                        need(met["action_sha256"]==hashlib.sha256(pred.tobytes()).hexdigest()
                             and met["query_frame"]==origin and met["teacher_onset_offset"]==offset,
                             "prediction clock or bytes drift")
                        group=split(pred[offset:],y,z)
                        shared=met["shared_postfork_actions"]
                        check=split(pred[offset:offset+shared],y[:shared],z[:shared])
                        need(sum(x["teacher_switch_misses"]+x["teacher_unchanged_misses"] for x in check.values())
                             ==met["schedule_aligned"]["repair_grip_mismatch_count"],
                             "independent overlap metric differs")
                        for hand,result in group.items():
                            label=f"{point}/{hand}/{model}"
                            global_totals[label].update(result)
                            by_task[f"{task}/{label}"].update(result)
                            if result["changed_controls"]:
                                counts[point,hand].add((task,s))
                                cdiff[point,hand,model][task,s]+=result["teacher_switch_misses"]
                        evidence.append(dict(task=task,train_seed=s,model=model,point=point,flow_seed=seed,
                                             physical_slice=[cut,cut+count],true_teacher_grip_results=group))
    need(not recorded and not raw and len(evidence)==184, "unaccounted case")
    families = {}
    for point,hand in product(PTS,HANDS):
        k = f"{point}/{hand}"
        a,b=(cdiff[point,hand,m] for m in MODELS)
        need(set(a)==set(b)==counts[point,hand],"mismatched eligible family sets")
        families[k]=resolution(a,b)
        v,w=(global_totals[f"{k}/{m}"] for m in MODELS)
        need(v["changed_controls"]==w["changed_controls"] and v["unchanged_controls"]==w["unchanged_controls"],
             "unpaired physical control counts")
        families[k]["unique_physical_teacher_switch_controls"]=v["changed_controls"]//2
    return dict(kind="train-only-r5-teacher-switch-custody-v1", source_sha256={str(p.relative_to(E)):h for p,h in FILES.items()},
                episode_file_custody=custody, verified_physical_train_families=23, matched_predictions=184,
                physical_controls_not_independent_predictive_samples=True,
                at_fork_is_hypothetical_off_clock=True, preceding_matches_native_query_but_is_open_loop=True,
                not_heldout_or_closed_loop_evidence=True, no_optimizer_or_gpu=True,
                aggregate={k:dict(v) for k,v in sorted(global_totals.items())},
                by_task={k:dict(v) for k,v in sorted(by_task.items())},
                by_switch_family=families, paired_rows=evidence)


if __name__=="__main__":
    out=Path(sys.argv[1])
    report=material()
    with out.open("x") as f:
        f.write(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(sha(out))
    for k,v in report["by_switch_family"].items():
        a,b=[report["aggregate"][f"{k}/{m}"] for m in MODELS]
        print(k,v,"R4->R5 pair misses",a["teacher_switch_misses"],"->",b["teacher_switch_misses"],
              "out of",a["changed_controls"])
