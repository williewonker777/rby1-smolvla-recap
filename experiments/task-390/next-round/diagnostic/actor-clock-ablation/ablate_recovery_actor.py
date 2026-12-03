"""Train-only CPU intervention-clock contrast on all 23 latest real repairs.

No active candidate/source edits, no evaluation episodes or scores, no optimizer.
Same physical original-camera frames and fixed noise for each policy and wording.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
N = HERE.parents[1]
E = N.parent
sys.path.insert(0, str(E/"followup/code"))
import diagnose_actor_corrections as core
from audit_actor_correction_probe import verify_metric

NAME = "simulated-training-recovery-response-clock-v1"
REG = HERE/"registration.json"
INDEX = N/"repair-index.json"
CORPUS = N/"corpus.json"
LINEAGE = N/"candidate-lineage-attestation.json"
NOISE = (3119, 7231)
POLICIES = {
    "B0": (core.MODELS["B0"][0], ("none",)),
    "R3": (core.MODELS["R3"][0], ("positive", "negative")),
    "R4": (N/"specialist-ready/deploy/pretrained_model", ("positive", "negative")),
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def binding():
    from collect_recap_rollouts import policy_identity
    ri, c, ln = map(core.load, (INDEX, CORPUS, LINEAGE))
    need(ri["complete"] and ri["valid_latest_behavior_rollouts"] == 50 and ri["corrected_successes"] == 23
         and c["production_complete"] and ln["verified"] and ln["all_train_only"], "incomplete actual latest TRAIN pipeline")
    learned = core.load(Path(ln["source_registry"]))
    need(learned["all_train_only"] and learned["valid_latest_parents"] == 50
         and core.sha(Path(ln["source_registry"])) == ln["source_registry_sha256"],
         "a training-only Round02 policy receipt is required")
    actor = core.load(N/"specialist-ready/actor_run.json")
    by_root = {str(p["dataset_root"]): p for p in c["episodes"]}
    older = {p["dataset_root"] for p in core.load(E/"round-01/corpus.json")["episodes"]}
    forks = []
    for r in ri["records"]:
        if not r["original_success"]:
            continue
        a, b = Path(r["parent"]), Path(r["child"])
        pm, cm = core.load(a/"manifest.json"), core.load(b/"manifest.json")
        source = by_root[str(b/"dataset")]
        receipt = N/"replay-audits"/f"{r['task']}-{r['seed']}.json"
        actor_draws = actor["optimizer_consumed_counts"].get(f"verified_episode:{source['episode_index']}", 0)
        t = r["cut"]
        need(core.load(receipt) == r and r["error"] == 0 and r["teacher_actions"] >= 50 and actor_draws > 0
             and source["correction_verified"] and source["success"] and source["actor_start"] == t
             and pm["split"] == cm["split"] == "train" and pm["success_original"] is False
             and cm["success_original"] is True and cm["no_reset_after_takeover"] is True
             and 4030 <= pm["seed"] == cm["seed"] == r["seed"] <= 4034
             and pm["task"] == cm["task"] == r["task"] and pm["policy"]["sha256"] == core.IDENTITIES["R3"]
             and pm["n_action_steps"] == cm["n_action_steps"] == 50
             and cm["parent_manifest_sha256"] == core.sha(a/"manifest.json")
             and cm["parent_execution_sha256"] == core.sha(a/"execution.npz")
             and r["files_sha256"]["execution.npz"] == core.sha(b/"execution.npz")
             and str(b/"dataset") not in older, "not an actual latest physically corrected TRAIN branch")
        images = sorted((a/"dataset/videos").rglob("*.mp4"))
        need(len(images) == 3, "all original observation videos required")
        files = [a/"manifest.json", a/"execution.npz", b/"manifest.json", b/"execution.npz",
                 a/"dataset/data/chunk-000/file-000.parquet", receipt, *images]
        forks.append(dict(task=r["task"], seed=r["seed"], parent=str(a), child=str(b), frame=t,
                          in_R3_policy_training=False, in_R4_policy_training=True, real_optimizer_draws_R4=actor_draws,
                          preceding_50_grid=t//50*50, offset_in_50_grid=t%50,
                          input_sha256={str(p): core.sha(p) for p in files}))
    need(len(forks) == 23 and sum(p["real_optimizer_draws_R4"] for p in forks) == learned["latest_verified_repair_draws"] == 526,
         "latest actual correction optimizer cover changed")
    policies = {}
    for name, (p, conditions) in POLICIES.items():
        identity = policy_identity(p)
        binary = identity["files_sha256"]["model.safetensors"]
        if name == "R4":
            sealed = learned["verified_policy_identity"]
            need(binary == ln["candidate_sha256"] == sealed["model_sha256"] and
                 identity["path"] == sealed["path"] and identity["files_sha256"] == dict(sealed["files"]),
                 "different R4 checkpoint")
        else:
            need(identity["sha256"] == core.IDENTITIES[name], "different original model")
        policies[name] = dict(policy_identity=identity, conditions=list(conditions), model_sha256=binary)
    return dict(kind=NAME, train_diagnostic_only=True, no_heldout_reading=True,
                source_sha256=core.sha(Path(__file__)), shared_code_sha256=core.sha(Path(core.__file__)),
                corpus_sha256=core.sha(CORPUS), intervention_index_sha256=core.sha(INDEX), policy_lineage_sha256=core.sha(LINEAGE),
                noise_seeds=list(NOISE), forks=forks, policies=policies,
                primary="equal weight per task over its latest successful-repair forks; difference (R4+ minus R3+) "
                        "to actual teacher arms in shared short post-fork range from the preceding stock query",
                contrasts=["B0 normal text, R3 and R4 both positive and negative text",
                           "exact fork (possibly off clock) versus preceding queue decision; exact same compared REF actions"],
                limitation="all 23 positive repair suffixes consumed by R4; this is a training diagnostic, not generalization")


def run(reg):
    # Use the reviewed inference helper unchanged in this separate process.
    core.OUT, core.REG, core.ARM_SEEDS, core.MODELS = HERE, REG, NOISE, POLICIES
    output = core.sample(reg)
    need(output["actor_updates"] == 0 and not output["policy_eval_used"], "not a CPU read-only probe")
    output["latest_23_in_R4_training"] = True
    core.save_once(HERE/"results.json", output)


def verify(reg):
    from collections import defaultdict
    res = core.load(HERE/"results.json")
    af = HERE/"cpu-actions.npz"
    need(res["registration_sha256"] == core.sha(REG) and res["action_file_sha256"] == core.sha(af)
         and res["latest_23_in_R4_training"] and res["actor_updates"] == 0 and not res["policy_eval_used"],
         "unbound CPU action records")
    arms = [(n, k) for n, (_, tags) in POLICIES.items() for k in tags]
    cases = {(c["task"], c["seed"]): c for c in reg["forks"]}
    rows = {(r["task"], r["seed"], r["policy"], r["condition"], r["point"], r["noise_seed"]): r for r in res["cases"]}
    need(set(rows) == {(t, s, arm, tag, pt, z) for (t, s), (arm, tag), pt, z in product(cases, arms, core.POINTS, NOISE)}
         and len(rows) == len(res["cases"]), "incomplete matched predictions")
    data = defaultdict(list)
    observed_keys = set()
    with np.load(af, allow_pickle=False) as f:
        for (task, seed), fi in cases.items():
            with np.load(Path(fi["parent"])/"execution.npz", allow_pickle=False) as u, np.load(Path(fi["child"])/"execution.npz", allow_pickle=False) as v:
                raw, teacher = u["actions"], v["actions"]
            obs = fi["frame"]
            shared = min(25, 50-fi["offset_in_50_grid"])
            text = core.load(Path(fi["parent"])/"manifest.json")["instruction"]
            for (arm, tag), pt in product(arms, core.POINTS):
                start = obs if pt == "at_fork" else fi["preceding_50_grid"]
                ix = obs-start
                name = f"{arm}_{tag}_{task}_{seed}_{pt}"
                observed_keys.add(name)
                b = f[name]
                need(b.shape == (len(NOISE), 50, 16) and np.isfinite(b).all(), "bad saved solved CPU actions")
                for k, z in enumerate(NOISE):
                    n = rows[task, seed, arm, tag, pt, z]
                    intended_text = text if tag == "none" else f"{text}\nAdvantage: {tag}"
                    need(n["action_sha256"] == hashlib.sha256(b[k].tobytes()).hexdigest()
                         and n["query_frame"] == start and n["teacher_onset_offset"] == ix and n["shared_postfork_actions"] == shared
                         and n["token_text"].strip() == intended_text,
                         "action proof does not match actual clock")
                    met = n["schedule_aligned"]
                    verify_metric(met, b[k, ix:ix+shared], raw[obs:obs+shared], teacher[obs:obs+shared])
                    data[pt, task, arm, tag].append(
                        [met["arm_RMSE_to_success_rad"], met["arm_RMSE_to_failed_parent_rad"], met["repair_grip_mismatch_count"]/(2*shared)])
        need(set(f.files) == observed_keys, "unused CPU action results")
    by_task, macro = {}, {}
    for pt in core.POINTS:
        by_task[pt] = {}
        for task in sorted({k[0] for k in cases}):
            by_task[pt][task] = {f"{a}:{k}": np.mean(data[pt,task,a,k], axis=0).tolist() for a,k in arms}
        macro[pt] = {f"{a}:{k}": np.mean([v[f"{a}:{k}"] for v in by_task[pt].values()], axis=0).tolist() for a,k in arms}
    return dict(kind="audited-all-latest-train-repair-actor-diagnostic-v1", training_success_claim=False,
                policy_generalization_claim=False, models_changed=False, rows=len(rows), independent_tasks=len(by_task["at_fork"]),
                episode_forks=len(cases), result_sha256=core.sha(HERE/"results.json"),
                columns=["arm_rmse_to_teacher_rad", "arm_rmse_to_parent_rad", "gripper_mismatch_fraction_to_teacher"],
                by_task=by_task, task_macro=macro,
                r4_minus_r3_teacher_action_error={pt: macro[pt]["R4:positive"][0]-macro[pt]["R3:positive"][0] for pt in core.POINTS},
                limitation="paired TRAIN recordings; several different actions can succeed; no second sim and no evaluation data")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "sample", "audit"))
    a = p.parse_args()
    if a.mode == "register":
        core.save_once(REG, binding())
        print("REGISTERED_REAL_LATEST_REPAIR_ACTOR_CONTRAST", core.sha(REG), flush=True)
    else:
        b = core.load(REG)
        need(b == binding(), "changed frozen inference inputs")
        if a.mode == "sample":
            need(not (HERE/"cpu-actions.npz").exists() and not (HERE/"results.json").exists(), "reuse existing CPU result")
            run(b)
        else:
            core.save_once(HERE/"audit.json", verify(b))
            print("AUDITED_REAL_LATEST_REPAIR_ACTOR_CONTRAST", core.sha(HERE/"audit.json"), flush=True)
