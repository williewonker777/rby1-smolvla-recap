"""Read-only reconciliation of actual R5 optimizer frames with physical TRAIN clocks."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
T = E / "round-03-training"
CHUNK = 50
PREFIX = "clock_frame_v1:"
MODEL = "3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf"
LATEST = range(4035, 4040)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(counts, episodes):
    observed = defaultdict(Counter)
    source, roles, families = Counter(), Counter(), Counter()
    for key, n in counts.items():
        if not key.startswith(PREFIX):
            continue
        i, t = (int(piece) for piece in key[len(PREFIX):].split(":"))
        need(key == f"{PREFIX}{i}:{t}" and i in episodes and type(n) is int and n > 0,
             "invalid frame draw entry")
        e = episodes[i]
        need(e["actor_start"] <= t < e["preterminal_actions"], "outside genuine actor window")
        if e["source"] == "scripted_recovery":
            need(e["success"] is True and e["correction_verified"] is True, "failed teacher reached optimizer")
            state = "entry" if t == e["actor_start"] else "continuation"
            alignment = "on_clock" if t % CHUNK == 0 else "off_clock"
            role = f"teacher_{state}_{alignment}"
        else:
            role = "ordinary"
        observed[i][t] += n
        source[e["source"]] += n
        families[e["family"]] += n
        roles[role] += n
    need({f"episode:{i}": sum(draw.values()) for i, draw in observed.items()} ==
         {k: v for k, v in counts.items() if k.startswith("episode:")}, "episode counter mismatch")
    need({f"family:{f}": n for f, n in families.items()} ==
         {k: v for k, v in counts.items() if k.startswith("family:")}, "family counter mismatch")
    need({f"verified_episode:{i}": sum(draw.values()) for i, draw in observed.items()
          if episodes[i]["source"] == "scripted_recovery"} ==
         {k: v for k, v in counts.items() if k.startswith("verified_episode:")}, "teacher counter mismatch")
    need(all(counts.get(k, 0) == v for k, v in source.items()), "global source mismatch")
    return observed, dict(roles), dict(source)


def timing(cut, stop, student_draws):
    need(type(cut) is int and 0 < cut < stop, "invalid true intervention")
    previous = cut - cut % CHUNK
    next_clock = previous if previous == cut else previous + CHUNK
    return dict(
        takeover=cut, preceding_or_equal_native_query=previous,
        original_controls_after_last_query_before_takeover=cut-previous,
        controls_to_first_native_grid_at_or_after_takeover=next_clock-cut,
        true_initial_query_is_teacher_entry=cut == previous,
        teacher_draws=sum(student_draws.values()),
        exact_entry_draws=student_draws.get(cut, 0),
        first_ten_entry_region_draws=sum(n for t, n in student_draws.items() if cut <= t < cut+10),
        on_clock_continuation_draws=sum(n for t, n in student_draws.items() if t > cut and t % CHUNK == 0),
        earliest_teacher_start_offset=min(student_draws, default=stop)-cut if student_draws else None,
    )


def physical_branch(audit, parent, child):
    p, c = Path(audit["parent"]), Path(audit["child"])
    cut = audit["cut"]
    need(p / "dataset" == Path(parent["dataset_root"]) and c / "dataset" == Path(child["dataset_root"])
         and cut == child["actor_start"] and audit["original_success"] is True
         and parent["success"] is False and child["success"] is True and audit["error"] == 0.,
         "not a same-family actual train recovery")
    pf, cf = p / "execution.npz", c / "execution.npz"
    pm, cm = load(p / "manifest.json"), load(c / "manifest.json")
    need(pm["split"] == cm["split"] == "train" and pm["n_action_steps"] == cm["n_action_steps"] == CHUNK
         and cm["no_reset_after_takeover"] is True and cm["parent_execution_sha256"] == sha(pf)
         and audit["files_sha256"]["execution.npz"] == sha(cf),
         "missing immutable physical capture provenance")
    with np.load(pf, allow_pickle=False) as old, np.load(cf, allow_pickle=False) as repair:
        need(np.array_equal(repair["actions"][:cut], old["actions"][:cut])
             and np.array_equal(repair["simulator_targets"][:cut], old["simulator_targets"][:cut])
             and np.array_equal(repair["states"][:cut+1], old["states"][:cut+1])
             and not repair["controller"][:cut].any() and (repair["controller"][cut:] == 1).all()
             and len(repair["actions"])-cut == audit["teacher_actions"], "actual control boundary differs")


def material():
    actor = T / "actor-train-raw/actor_run.json"
    overlay = T / "actor-train-raw/retention-overlay-receipt.json"
    release = T / "actor-train-audit.json"
    corpus = T / "corpus.json"
    label = T / "fixed-equal-value/value-labels.npz"
    repair_index = E / "round-03-repairs/repair-index.json"
    model = T / "actor-train-ready/deploy/pretrained_model/model.safetensors"
    proof, run, over, c, index = (load(p) for p in (release, actor, overlay, corpus, repair_index))
    need(proof["verified"] is True and proof["model_sha256"] == run["model_sha256"] == MODEL == sha(model)
         and proof["stock_actor_sha256"] == sha(actor) and proof["frame_overlay_sha256"] == sha(overlay)
         and run["manifest_sha256"] == sha(corpus) and run["labels_sha256"] == sha(label)
         and c["children_sha256"] == sha(repair_index) and index["complete"] is True,
         "actual R5 training/repair input drift")
    episodes = {e["episode_index"]: e for e in c["episodes"]}
    need(len(episodes) == len(c["episodes"]) == 947, "wrong physical corpus")
    observed, timing_roles, data_sources = unpack(run["optimizer_consumed_counts"], episodes)
    prior = over["main_frames"]
    need(prior["by_decision_role"] == timing_roles and prior["by_source"] == data_sources
         and sum(data_sources.values()) == proof["optimizer_main_draws"] == run["steps"] * run["batch_size"] == 24000,
         "exact observer draw counts disagree")
    old_entry_available = [e["family"] for e in episodes.values()
                           if e["source"] == "scripted_recovery" and e["success"] is True
                           and e["actor_start"] % CHUNK == 0]
    old_entry_sampled = [e["family"] for i, e in episodes.items()
                         if e["family"] in old_entry_available and e["source"] == "scripted_recovery"
                         and observed[i].get(e["actor_start"], 0) > 0]
    families = defaultdict(list)
    for e in episodes.values():
        families[e["family"]].append(e)
    cases = []
    with np.load(label, allow_pickle=False) as labels:
        for a in index["records"]:
            if not a["actor_positive_eligible"]:
                continue
            f = f"{a['task']}:{a['seed']}"
            p, t = families[f]
            need(p["source"] == "autonomous" and p["calibration"] is True and t["source"] == "scripted_recovery"
                 and a["seed"] in LATEST, "wrong registered parent or teacher source")
            physical_branch(a, p, t)
            pi, ti = p["episode_index"], t["episode_index"]
            row = timing(a["cut"], t["preterminal_actions"], observed[ti])
            q = row["preceding_or_equal_native_query"]
            flag = labels[f"labels_{pi}"]
            need(flag.shape == (p["preterminal_actions"],) and flag[q] in (0, 1), "invalid failed-parent label")
            cases.append(dict(task=a["task"], seed=a["seed"], family=f, parent_episode_index=pi,
                              successful_repair_episode_index=ti, reachable_failed_parent_query_pre_drop_label=int(flag[q]),
                              actual_failed_parent_query_draws=observed[pi].get(q, 0),
                              actual_any_failed_parent_draws=sum(observed[pi].values()), **row))
    need(len(cases) == index["corrected_successes"] == 23 and
         sum(x["teacher_draws"] for x in cases) == proof["latest_correction_draws"] == 314,
         "wrong latest verified draw population")
    return dict(
        kind="round03-actual-r5-draw-clock-custody-v1", train_only=True, estimator_of_robot_success=False,
        optimizer_updates=run["steps"], all_actor_roles=timing_roles,
        actual_native_teacher_entry_families_available=old_entry_available,
        actual_native_teacher_entry_families_consumed=old_entry_sampled,
        latest_successfully_repaired_families=len(cases),
        latest_trajectories_with_true_on_clock_entry=sum(x["true_initial_query_is_teacher_entry"] for x in cases),
        latest_exact_entry_actual_draws=sum(x["exact_entry_draws"] for x in cases),
        latest_families_with_exact_entry_draw=sum(x["exact_entry_draws"] > 0 for x in cases),
        latest_families_with_first10_draw=sum(x["first_ten_entry_region_draws"] > 0 for x in cases),
        latest_on_clock_continuation_actual_draws=sum(x["on_clock_continuation_draws"] for x in cases),
        latest_families_having_real_failed_parent_preceding_grid_draw=sum(x["actual_failed_parent_query_draws"] > 0 for x in cases),
        latest_actual_failed_parent_preceding_grid_draws=sum(x["actual_failed_parent_query_draws"] for x in cases),
        median_original_controls_from_last_query_to_teacher=median(x["original_controls_after_last_query_before_takeover"] for x in cases),
        pre_dropout_label_is_not_a_logged_conditional_choice=True,
        inputs_sha256={str(p.relative_to(E)): sha(p) for p in (release, actor, overlay, corpus, label, repair_index)},
        cases=cases,
    )


if __name__ == "__main__":
    doc = material()
    out = HERE / "actual-clock-custody.json"
    with out.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: v for k, v in doc.items() if k not in ("cases", "inputs_sha256")}, sort_keys=True))
    print(sha(out))
