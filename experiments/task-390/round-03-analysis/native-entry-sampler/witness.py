"""Isolated CPU witness: vary a draw only within an already selected recovery task."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
T = E / "round-03-training"
CORPUS = "d414d1808f56b30f3aa9f31a0fb00d01d238931096292956402cafe5d307ea49"
TRAIN_PROOF = "9f00173144cf170f2dd6786a98af3d2c3e6c9d35d681e4cb2cd4b59d10dba0e3"
CLOCK = "0c8f8f5ad989f26a8d02b60ea5eb16a34d3135951a0ec2735d7178aa266391ca"
CHUNK = 50
ROLE = "scripted_recovery"
PREFIX = "clock_frame_v1:"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def verified_recovery(e):
    return (e["source"] == ROLE and e.get("success") is True
            and e.get("correction_verified") is True)


def on_clock(e, p):
    return (verified_recovery(e) and p["source"] == "autonomous"
            and p["success"] is False and e["family"] == p["family"]
            and p.get("n_action_steps") == CHUNK
            and 0 < e["actor_start"] < min(e["preterminal_actions"], p["preterminal_actions"])
            and e["actor_start"] % CHUNK == 0)


def bind_entry(p, e, labels):
    require(on_clock(e, p), "not a plausible native entry")
    parent, child = (Path(x["dataset_root"]).parent.resolve() for x in (p, e))
    require(parent.is_relative_to(E) and child.is_relative_to(E), "non-TRAIN evidence path")
    pm, cm = (x / "manifest.json" for x in (parent, child))
    pe, ce = (x / "execution.npz" for x in (parent, child))
    a, b = load(pm), load(cm)
    cut, stop = e["actor_start"], e["preterminal_actions"]
    ph, ch = (sha(x) for x in (pm, cm))
    pexec = sha(pe)
    require(a["split"] == b["split"] == "train" and a["train_eligible"] is True
            and b["train_eligible"] is True
            and a["task"] == b["task"] == e["task"] and a["seed"] == b["seed"] == e["seed"]
            and a["scene_sha256"] == b["scene_sha256"]
            and a["success_original"] is False and b["success_original"] is True
            and b["correction_verified"] is True and b["no_reset_after_takeover"] is True
            and b["max_replay_state_error"] == 0.0
            and a["n_action_steps"] == b["n_action_steps"] == CHUNK
            and b["prefix_actions"] == cut and b["executed_actions"] == stop
            and ph == p["source_manifest_sha256"] == e["parent_manifest_sha256"] == b["parent_manifest_sha256"]
            and ch == e["branch_manifest_sha256"] == e["source_manifest_sha256"]
            and pexec == e["parent_execution_sha256"] == b["parent_execution_sha256"],
            "missing original physical, split, or causal provenance")
    term = child / b["terminal_observation"]
    require(sha(term) == e["terminal_sha256"], "terminal observation artifact drift")
    require(b["source_controller_segments"] == [
        {"start": 0, "stop": cut, "owner": "autonomous_policy"},
        {"start": cut, "stop": stop, "owner": "scripted_recovery"},
    ], "invalid controller segmentation")
    require(stop - cut >= CHUNK and labels.shape == (stop,) and int(labels[cut]) == 1,
            "invalid positive native chunk opportunity")
    with np.load(pe, allow_pickle=False) as old, np.load(ce, allow_pickle=False) as new:
        require(len(old["actions"]) == p["preterminal_actions"] and len(new["actions"]) == stop
                and np.array_equal(new["states"][:cut+1], old["states"][:cut+1])
                and np.array_equal(new["camera_times"][:cut+1], old["camera_times"][:cut+1])
                and np.array_equal(new["actions"][:cut], old["actions"][:cut])
                and np.array_equal(new["simulator_targets"][:cut], old["simulator_targets"][:cut])
                and not np.array_equal(new["simulator_targets"][cut], old["simulator_targets"][cut])
                and new["controller"].shape == (stop,)
                and not new["controller"][:cut].any() and (new["controller"][cut:] == 1).all(),
                "replay history, camera clocks, or actual changed boundary drift")
    return dict(
        task=e["task"], family=e["family"], parent=p["episode_index"], child=e["episode_index"],
        take_over=cut, actor_actions=stop, parent_manifest_sha256=ph,
        child_manifest_sha256=ch, parent_execution_sha256=pexec, child_execution_sha256=sha(ce),
        terminal_sha256=sha(term), exact_replayed_controls=cut,
        same_robot_state_and_camera_clocks_at_takeover=True,
        raw_image_identity_claim=False, teacher_chunks_available=(stop-cut)//CHUNK,
    )


def reconsider(slot, episodes, entries_by_task, rng):
    """Keep unchanged source/task; conditionally replace genuine suffix draw by a vetted entry.

    A caller in actual future training must select ordinary source, task and suffix first.
    This function does not authorize training or any behavioral inference.
    """
    i, t = slot
    original = episodes[i]
    require(original["actor_start"] <= t < original["preterminal_actions"], "invalid frame")
    if original["source"] != ROLE:
        return slot
    require(verified_recovery(original), "unsuccessful/unverified recovery cannot enter actor")
    candidates = entries_by_task.get(original["task"], ())
    if not candidates or rng.random() >= .5:
        return slot
    j, cut = rng.choice(candidates)
    candidate = episodes[j]
    require(candidate["task"] == original["task"] and verified_recovery(candidate)
            and candidate["actor_start"] == cut and 0 < cut < candidate["preterminal_actions"]
            and cut % CHUNK == 0, "invalid or cross-task physical entry")
    return (j, cut)


def material():
    corpus, run, proof, labels, clock = (
        T / "corpus.json", T / "actor-train-raw/actor_run.json", T / "actor-train-audit.json",
        T / "fixed-equal-value/value-labels.npz", HERE.parent / "r5-frame-custody/actual-clock-custody.json",
    )
    require((sha(corpus), sha(proof), sha(clock)) == (CORPUS, TRAIN_PROOF, CLOCK), "input drift")
    c, r, a, audit = (load(x) for x in (corpus, run, proof, clock))
    require(c["production_complete"] is True and c["diagnostic_only"] is False
            and a["verified"] is True and audit["train_only"] is True
            and a["stock_actor_sha256"] == sha(run) and r["manifest_sha256"] == CORPUS
            and r["labels_sha256"] == sha(labels) and a["optimizer_main_draws"] == 24000,
            "not verified actual R5 TRAIN lineage")
    episodes = {e["episode_index"]: e for e in c["episodes"]}
    require(len(episodes) == len(c["episodes"]) == 947, "incomplete TRAIN census")
    repaired = [e for e in episodes.values() if verified_recovery(e)]
    parents = {e["family"]: e for e in episodes.values() if e["source"] == "autonomous"}
    require(len(parents) == sum(e["source"] == "autonomous" for e in episodes.values()), "ambiguous family")
    entries, by_task = [], defaultdict(list)
    with np.load(labels, allow_pickle=False) as data:
        for child in repaired:
            parent = parents[child["family"]]
            if on_clock(child, parent):
                row = bind_entry(parent, child, data[f"labels_{child['episode_index']}"])
                entries.append(row)
                by_task[row["task"]].append((row["child"], row["take_over"]))
    require(len(repaired) == 75 and {r["family"] for r in entries}
            == set(audit["actual_native_teacher_entry_families_available"]) == {"T3:4027"}
            and audit["latest_trajectories_with_true_on_clock_entry"] == 0, "clock census drift")
    frozen = {task: tuple(sorted(members)) for task, members in by_task.items()}
    counts = r["optimizer_consumed_counts"]

    def group(slots):
        result = Counter()
        for (i, _), n in slots.items():
            e = episodes[i]
            result[(e["source"], e["task"])] += n
        return result

    before = Counter()
    for key, n in counts.items():
        if not key.startswith(PREFIX):
            continue
        i, t = (int(piece) for piece in key[len(PREFIX):].split(":"))
        require(key == f"{PREFIX}{i}:{t}" and type(n) is int and n > 0 and i in episodes,
                "invalid recorded clock row")
        before[i, t] += n
    require(sum(before.values()) == 24000 and sum(before.values()) == r["steps"] * r["batch_size"],
            "incomplete optimizer frame reconciliation")
    rng = random.Random(39004)
    after = Counter()
    by_choice = Counter()
    for slot, n in sorted(before.items()):
        for _ in range(n):
            out = reconsider(slot, episodes, frozen, rng)
            after[out] += 1
            by_choice["changed"] += out != slot
    exact = {s for x in frozen.values() for s in x}
    require(group(before) == group(after)
            and {k: v for k, v in before.items() if episodes[k[0]]["source"] != ROLE}
            == {k: v for k, v in after.items() if episodes[k[0]]["source"] != ROLE}
            and sum(before[s] for s in exact) == 0
            and sum(after[s] for s in exact) == by_choice["changed"] > 0,
            "within-task counterfactual did not isolate changed clock entries")
    return dict(
        kind="round03-train-only-native-entry-sampler-witness-v1",
        inputs_sha256={str(p.relative_to(E)): sha(p) for p in (corpus, run, proof, labels, clock)},
        physical_historical_native_entries=entries, total_verified_physical_recoveries=len(repaired),
        newly_collected_native_entries=0, sorted_frame_multiset_not_recorded_update_order=True,
        seed=39004, chance_within_eligible_recovery_task=.5,
        all_source_task_cells_equal=True, ordinary_frame_multiset_equal=True,
        observed_stock_native_entry_draws=sum(before[s] for s in exact),
        counterfactual_native_entry_draws=sum(after[s] for s in exact),
        observed_source_task_slots={f"{s}/{t}": n for (s, t), n in sorted(group(before).items())},
        retains_all_original_episodes=True, potential_single_family_repeat_warning=True,
        optimizer_run=False, edits_production_sampler=False, behavior_or_generalization_claim=False,
        production_eligible=False,
        activation_needs="separate registration plus at least one newly verified physical TRAIN native entry",
    )


if __name__ == "__main__":
    receipt = material()
    target = Path(sys.argv[1])
    with target.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"{sha(target)}  {target}")
