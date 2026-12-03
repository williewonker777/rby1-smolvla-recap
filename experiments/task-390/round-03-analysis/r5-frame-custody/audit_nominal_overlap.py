"""Reconcile exact diagnostic input frames with actual main and auxiliary draws."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from audit import E, HERE, T, load, need, sha, unpack


def group(seed):
    if 4000 <= seed < 4020:
        return "archived_B0_success"
    if 4030 <= seed < 4035:
        return "latest_R3_success"
    if 4035 <= seed < 4040:
        return "latest_R4_success"
    raise ValueError("analysis parent not from a registered physical population")


def verify_parent(case, e):
    """Historical B0 is in the merged physical dataset, not a path alias."""
    parent = Path(case["parent"])
    man = load(parent / "manifest.json")
    g = group(case["seed"])
    need(case["split"] == g and man["split"] == "train"
         and man["task"] == case["task"] and man["seed"] == case["seed"]
         and man["success_original"] is e["success"] is True
         and sha(parent / "manifest.json") == e["source_manifest_sha256"]
         and man["policy"]["sha256"] == e["policy_sha256"]
         and man["n_action_steps"] == 50,
         "not exactly the recorded physical successful parent")
    need(g == "archived_B0_success" or Path(e["dataset_root"]).parent.resolve() == parent.resolve(),
         "latest physical parent path differs")
    # Reconstruct the pinned LeRobot rollout numeric hashing convention over
    # the raw original controls, including historical merged-source frames.
    h = hashlib.sha256()
    with np.load(parent/"execution.npz", allow_pickle=False) as x:
        for key in ("states", "actions"):
            a = np.asarray(x[key], dtype="<f4")
            need(a.shape == (e["row_count"], 16) and np.isfinite(a).all(), "physical parent numeric shape")
            h.update(str(a.shape).encode())
            h.update(a.tobytes(order="C"))
    need(h.hexdigest() == e["numeric_sha256"], "same family but different physical parent rows")


def material():
    diagnostics = HERE.parent / "r5-nominal-retention"
    cache = T / "retention/production"
    final = T / "actor-train-audit.json"
    actor = T / "actor-train-raw/actor_run.json"
    overlay = T / "actor-train-raw/retention-overlay-receipt.json"
    proof, draws, over = (load(p) for p in (final, actor, overlay))
    schedule, index = (load(cache / n) for n in ("schedule.json", "cache-index.json"))
    cases, note = (load(diagnostics / n) for n in ("cases.json", "audit.json"))
    need(note["cases_sha256"] == sha(diagnostics / "cases.json")
         and cases["actor_audit_sha256"] == sha(final)
         and proof["cache_index_sha256"] == sha(cache / "cache-index.json")
         and proof["stock_actor_sha256"] == sha(actor) and proof["frame_overlay_sha256"] == sha(overlay)
         and index["schedule_file_sha256"] == sha(cache / "schedule.json")
         and over["main_frames"]["draws"] == proof["optimizer_main_draws"] == 24000,
         "nominal probe, real training or auxiliary lineage changed")
    es = {e["episode_index"]: e for e in load(T / "corpus.json")["episodes"]}
    ordinary = {e["family"]: e for e in es.values() if e["source"] == "autonomous"}
    observed, _, _ = unpack(draws["optimizer_consumed_counts"], es)
    aux = Counter()
    updates = over["auxiliary"]["actual_aux_update_records"]
    need(len(updates) == len(index["steps"]) == 1500 and len(schedule["entries"]) == 3000,
         "nominal auxiliary provenance gap")
    for u, update in enumerate(updates):
        expected = index["steps"][u]
        need(update["update"] == expected["update"] == u
             and update["entries"] == [2*u, 2*u+1]
             and all(update[k] == expected["receipt"][k] for k in ("arrays_sha256", "metadata_sha256")),
             "auxiliary record is not the actual processed cache pair")
        for i in update["entries"]:
            row = schedule["entries"][i]
            c = schedule["cases"][row["case_index"]]
            need(row["index"] == i and (row["task"], row["seed"]) == (c["task"], c["seed"])
                 and row["frame"] % 50 == 0 and group(row["seed"]) == "archived_B0_success",
                 "unexpected auxiliary source or clock")
            aux[(row["task"], row["seed"], row["frame"])] += 1
    rows = defaultdict(list)
    labels = T / "fixed-equal-value/value-labels.npz"
    need(draws["labels_sha256"] == sha(labels), "label snapshot changed")
    with np.load(labels, allow_pickle=False) as y:
        for case in cases["cases"]:
            task, seed = case["task"], case["seed"]
            e = ordinary[f"{task}:{seed}"]
            verify_parent(case, e)
            label = y[f"labels_{e['episode_index']}"]
            for f in case["frames"]:
                need(0 <= f < e["preterminal_actions"] and f % 50 == 0 and label[f] in (0, 1),
                     "wrong physical query or non-binary pre-dropout label")
                rows[group(seed)].append(dict(
                    task=task, seed=seed, native_frame=f,
                    exact_main_start_draws=observed[e["episode_index"]].get(f, 0),
                    exact_auxiliary_start_draws=aux[(task, seed, f)],
                    pre_dropout_label=int(label[f])))
    need({g:len(samples) for g, samples in rows.items()} == {
        "archived_B0_success":40, "latest_R3_success":42, "latest_R4_success":44},
         "nominal experiment no longer covers all 63 training parents")
    aggregates={}
    for g, samples in rows.items():
        aggregates[g]=dict(
            observations=len(samples), parent_families=len({(r["task"],r["seed"])for r in samples}),
            observations_exactly_sampled_main=sum(r["exact_main_start_draws"] > 0 for r in samples),
            observations_exactly_sampled_auxiliary=sum(r["exact_auxiliary_start_draws"] > 0 for r in samples),
            total_exact_matched_main_draws=sum(r["exact_main_start_draws"] for r in samples),
            total_exact_matched_auxiliary_draws=sum(r["exact_auxiliary_start_draws"] for r in samples),
            positive_value_labels_before_dropout=sum(r["pre_dropout_label"] for r in samples),
        )
    return dict(kind="r5-actual-nominal-training-exposure-overlap-v1", train_only=True,
                not_inference_on_held_out_scenes=True, not_causal=True,
                flags_are_pre_dropout_not_logged_prompt=True, actual_aux_draws=sum(aux.values()),
                exact_observation_ids_are_physical_rollout_frame_indices_not_a_video_byte_comparison=True,
                matched_nominal_exposure=aggregates, details=dict(rows),
                input_sha256={str(f.relative_to(E)):sha(f) for f in (
                    final, actor, overlay, labels, cache / "cache-index.json", cache / "schedule.json",
                    diagnostics / "cases.json", diagnostics / "audit.json")})


if __name__ == "__main__":
    out = HERE / "nominal-training-exposure.json"
    d = material()
    with out.open("x") as f:
        json.dump(d, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(d["matched_nominal_exposure"], sort_keys=True))
    print(sha(out))
