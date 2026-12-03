"""Build the cumulative Round03 training snapshot only after physical audits seal."""

import argparse
import json
import sys
from pathlib import Path

from capacity import E, HERE, TASKS, TRAIN, bound_contract, digest, verify_append

ACQ = E / "round-03-acquisition"
REPAIRS = E / "round-03-repairs"
PRIOR = E / "next-round/corpus.json"
OUT = HERE / "corpus.json"
sys.path[:0] = [str(ACQ), str(E / "next-round/code")]
import acquire
from round2_corpus import child_record, validate_physical, verify_dependencies, video_hashes
from build_recap_mixed import rollout_records


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def latest_parent(receipt, registration):
    task, seed = receipt["task"], receipt["seed"]
    root = Path(receipt["episode_dir"]).resolve()
    require(
        task in TASKS and type(seed) is int and seed in TRAIN and receipt["split"] == "train"
        and root == (ACQ / "autonomous/train" / task / f"seed-{seed}").resolve()
        and receipt["behavior_policy_sha256"] == registration["behavior_policy"]["sha256"],
        "wrong latest parent scope, physical root, or policy",
    )
    for name, key in (("manifest.json", "manifest_sha256"), ("execution.npz", "execution_sha256"),
                      ("terminal_observation.npz", "terminal_sha256")):
        require(digest(root / name) == receipt[key], "parent physical artifact changed: " + name)
    require(acquire.artifact_tree(root) == receipt["artifact_tree_sha256"], "parent camera/data tree changed")
    [row] = rollout_records(root, task, seed, registration["horizons"][task])
    require(
        row["success"] is receipt["original_success"] and row["preterminal_actions"] == receipt["actions"]
        and row["numeric_sha256"] == receipt["numeric_sha256"]
        and row["policy_sha256"] == receipt["behavior_policy_sha256"] and row["n_action_steps"] == 50,
        "actual parent outcome, action clock, or physical controls differ",
    )
    row.pop("terminal_source")
    row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0,
               family=f"{task}:{seed}", actor_start=0, calibration=True,
               terminal_path=str(root / "terminal_observation.npz"), video_sha256=video_hashes(root / "dataset"))
    return row


def frozen_acquisition_registration():
    """Post-collection verification of the already frozen acquisition.

    The acquisition-time future-seed search is not a lineage verifier: it
    intentionally rejects new directories with reserved IDs, which now
    correctly exist for verified descendants of these same failed parents.
    Recheck original immutable declarations, simulator, policy, and physical
    receipts instead. This never authorizes or creates a new parent capture.
    """
    bound_contract()
    doc = read(acquire.REG)
    require(
        doc["kind"] == "round03-r4-train-acquisition-v1" and doc["split"] == "train"
        and doc["seed_population"] == {task: list(TRAIN) for task in TASKS}
        and doc["output"] == str(acquire.OUTPUT) and doc["has_scripted_interventions"] is False
        and doc["human_control"] is False and doc["eligible_for_policy_evaluation"] is False,
        "sealed acquisition scope drift",
    )
    require(
        doc["model_sha256"] == acquire.MODEL_SHA and doc["evaluation_tree_sha256"] == acquire.TREE_SHA
        and doc["behavior_policy"] == acquire.behavior_policy()
        and doc["fixed_control"] == {"fps": 15, "chunk_size": 50, "n_action_steps": 50,
                                    "success_rule": "success_original", "device": "cuda:0"}
        and doc["horizons"] == read(E / "fixtures/eval_horizons.json")
        and doc["source_sha256"] == acquire.source_hashes(),
        "sealed acquisition physical contract drift",
    )
    require(all(digest(Path(path)) == initial for path, initial in doc["prior_declarations_sha256"].items())
            and doc["rejection"] == acquire.rejection_gate(), "original declarations or terminal gate drift")
    return doc


def sealed_parent_receipts():
    registration_sha = digest(ACQ / "registration.json")
    path = ACQ / "full-train-cohort.json"
    cohort = read(path)
    repair_binding = read(REPAIRS / "repair-contract.json")
    acquire_registration = frozen_acquisition_registration()
    require(
        cohort["kind"] == "sealed-next-recap-train-cohort-v1" and cohort["rollouts_complete"] is True
        and cohort["has_scripted_interventions"] is False and cohort["eligible_for_policy_evaluation"] is False
        and cohort["registration_sha256"] == registration_sha
        and repair_binding["acquisition_registration_sha256"] == registration_sha
        and repair_binding["cohort_sha256"] == digest(path)
        and repair_binding["behavior_policy"] == acquire_registration["behavior_policy"]
        and cohort["calibration_cohort"] == {task: list(TRAIN) for task in TASKS},
        "not a sealed full latest TRAIN cohort",
    )
    joined = []
    for task in TASKS:
        # Existing receipt required. The independent re-audit cannot substitute it.
        old_path = ACQ / "receipts" / f"{task}.json"
        old = read(old_path)
        expected = {
            "kind": "round03-sealed-train-task-v1", "registration_sha256": registration_sha, "task": task,
            "meter": acquire.meter_evidence(task, acquire_registration),
            "episodes": acquire.inspect_task(task, acquire_registration),
        }
        require(old == expected and repair_binding["acquisition_receipts_sha256"][str(old_path)] == digest(old_path),
                "latest per-task receipt differs on reread")
        joined.extend(old["episodes"])
    expected = {(task, seed) for task in TASKS for seed in TRAIN}
    require(joined == cohort["episodes"] and len(joined) == len(expected) == 50
            and {(r["task"], r["seed"]) for r in joined} == expected, "wrong latest parent population")
    return path, acquire_registration, joined


def sealed_repair_records(cohort, parents):
    index_path = REPAIRS / "repair-index.json"
    index = read(index_path)
    registration_sha = digest(REPAIRS / "repair-contract.json")
    require(
        index["kind"] == "round03-r4-baseline-physical-interventions-v1" and index["complete"] is True
        and index["valid_latest_behavior_rollouts"] == 50 and index["latest_cohort_sha256"] == digest(cohort)
        and index["latest_repair_registration_sha256"] == registration_sha,
        "wrong or incomplete R4 repair index",
    )
    failed = {(row["task"], row["seed"]): row for row in parents if row["original_success"] is False}
    rows = index["records"]
    keys = [(row["task"], row["seed"]) for row in rows]
    require(len(keys) == len(set(keys)) and set(keys) == set(failed),
            "must cover each actually failed parent exactly once, without treating success as failure")
    for audit in rows:
        task, seed = audit["task"], audit["seed"]
        root = REPAIRS / "repairs/train" / task / f"seed-{seed}"
        require(audit == read(REPAIRS / "audits" / f"{task}-{seed}.json")
                and audit["repair_registration_sha256"] == registration_sha
                and Path(audit["child"]).resolve() == root.resolve()
                and Path(audit["parent"]).resolve() == Path(failed[task, seed]["episode_dir"]).resolve()
                and audit["source"] == "scripted_recovery" and audit["verified_only_for_train"] is True
                and type(audit["original_success"]) is bool,
                "replay audit is not bound to its physical failed R4 parent")
        cut, positive = audit["cut"], audit["original_success"]
        require(audit["actor_positive_eligible"] is (cut is not None and positive)
                and audit["critic_eligible"] is (cut is not None)
                and (cut is not None or (not positive and audit["teacher_actions"] == 0))
                and (cut is None or audit["teacher_actions"] > 0), "incorrect replay eligibility")
    wins = sum(row["actor_positive_eligible"] for row in rows)
    require(wins > 0 and index["corrected_successes"] == wins,
            "no verified correction success to train the next candidate")
    return index_path, rows


def build():
    contract, prior = bound_contract()
    require(not OUT.exists(), "refuse to overwrite an existing training corpus")
    require((ACQ / "full-train-cohort.json").is_file() and (REPAIRS / "repair-index.json").is_file(),
            "production corpus waits for complete metered parents and repairs")
    verify_dependencies()
    validate_physical(prior)
    cohort, registration, parents = sealed_parent_receipts()
    index, repairs = sealed_repair_records(cohort, parents)
    ep = [dict(r, calibration=False) for r in prior["episodes"]]
    old_instructions = {r["task"]: r["instruction"] for r in ep if r["source"] == "oracle"}
    for receipt in parents:
        row = latest_parent(receipt, registration)
        require(row["instruction"] == old_instructions[row["task"]], "changed task instruction")
        ep.append(dict(row, episode_index=len(ep)))
    excluded = []
    for audit in repairs:
        row = child_record(audit, ep)
        if row is None:
            excluded.append({"reason": "no teacher takeover", "task": audit["task"], "seed": audit["seed"],
                             "trace_path": audit["child"]})
        else:
            ep.append(dict(row, episode_index=len(ep)))
    capacity = verify_append(prior["episodes"], ep, contract["capacity"])
    validate_physical(dict(episodes=ep[len(prior["episodes"]):]))
    doc = dict(prior, kind="round03-audited-cumulative-train-corpus-v1", episodes=ep,
               prior_corpus=str(PRIOR), prior_corpus_sha256=digest(PRIOR), cohort_sha256=digest(cohort),
               children_sha256=digest(index), capacity_contract_sha256=digest(HERE / "capacity-contract.json"),
               production_complete=True, diagnostic_only=False, excluded=excluded, latest_seeds=list(TRAIN),
               supplement_sha256=None, capacity_verified=capacity)
    with OUT.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    return capacity


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(build(), sort_keys=True))
