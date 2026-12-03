"""Round03-only append contract; no I/O beyond hash-bound declarations."""

import hashlib
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
E = HERE.parent
TASKS = tuple(f"T{i}" for i in range(1, 11))
TRAIN = range(4035, 4040)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bound_contract():
    contract = _read(HERE / "capacity-contract.json")
    cap = contract["capacity"]
    paths = {
        "round01_protocol_sha256": E / "protocol.json",
        "round02_physical_corpus_sha256": E / "next-round/corpus.json",
        "round03_acquisition_registration_sha256": E / "round-03-acquisition/registration.json",
    }
    _require(
        contract["kind"] == "round03-cumulative-train-capacity-and-actor-method-v1"
        and contract["frozen_references"] == {key: digest(path) for key, path in paths.items()}
        and contract["not_a_launch_authorization"] is True,
        "frozen Round03 contract binding differs",
    )
    prior = _read(paths["round02_physical_corpus_sha256"])
    old_limits = _read(paths["round01_protocol_sha256"])["history"]
    old = Counter(r["task"] for r in prior["episodes"])
    acquisition = _read(paths["round03_acquisition_registration_sha256"])
    _require(
        len(prior["episodes"]) == cap["previous_train_episodes"] == 874
        and old == cap["old_per_task_counts"]
        and cap["unchanged_global_limit"] == old_limits["max_train_episodes"] == 1000
        and max(old.values()) == old_limits["max_per_task"] == 100
        and cap["parents_per_task"] == len(TRAIN) == 5
        and cap["max_distinct_changed_branches_per_new_parent"] == 1
        and cap["max_per_task_by_registered_new_rows"] == {k: n + 10 for k, n in old.items()}
        and cap["round03_max_total_from_registered_sources"] == 974
        and acquisition["seed_population"] == {task: list(TRAIN) for task in TASKS},
        "frozen Round03 counts or acquisition population differ",
    )
    return contract, prior


def verify_append(prior_rows, combined_rows, cap):
    """Keep every old row byte-identical in content except calibration=false."""
    n = len(prior_rows)
    _require(
        Counter(row["task"] for row in prior_rows) == cap["old_per_task_counts"],
        "prior rows outside the capacity contract",
    )
    _require(
        [dict(row, calibration=False) for row in prior_rows] == combined_rows[:n]
        and all(type(row["episode_index"]) is int and row["episode_index"] == i
                for i, row in enumerate(combined_rows)),
        "discarded, reordered, or otherwise changed prior physical evidence",
    )
    _require(
        n <= len(combined_rows) <= min(cap["unchanged_global_limit"], cap["round03_max_total_from_registered_sources"]),
        "total trajectory cap",
    )
    per_task = Counter(row["task"] for row in combined_rows)
    _require(
        set(per_task) == set(TASKS)
        and all(count <= cap["max_per_task_by_registered_new_rows"][task] for task, count in per_task.items()),
        "per-task trajectory cap",
    )
    parents, children = {}, {}
    prior_families = {row["family"] for row in prior_rows}
    for row in combined_rows[n:]:
        task, seed = row["task"], row["seed"]
        key = (task, seed)
        family = f"{task}:{seed}"
        _require(
            task in TASKS and type(seed) is int and seed in TRAIN
            and row["family"] == family and family not in prior_families
            and type(row["success"]) is bool,
            "new row outside the registered latest training families",
        )
        if row["source"] == "autonomous":
            _require(
                key not in parents and row["calibration"] is True and row["actor_start"] == 0,
                "duplicate/noncalibration latest autonomous parent",
            )
            parents[key] = row
        else:
            _require(
                row["source"] == "scripted_recovery" and key not in children
                and row["calibration"] is False and row["correction_verified"] is row["success"]
                and type(row["actor_start"]) is int and 0 < row["actor_start"] < row["preterminal_actions"],
                "duplicate or unverified changed teacher branch",
            )
            children[key] = row
    _require(
        set(parents) == {(task, seed) for task in TASKS for seed in TRAIN},
        "missing or additional fixed calibration parents",
    )
    _require(
        all(key in parents and parents[key]["success"] is False
            and parents[key]["numeric_sha256"] != row["numeric_sha256"] for key, row in children.items()),
        "changed teacher branch must be distinct and bound to a real failed parent",
    )
    return {
        "prior_retained": n,
        "latest_parents": len(parents),
        "latest_changed_branches": len(children),
        "latest_actor_positive_branches": sum(row["success"] for row in children.values()),
        "latest_critic_only_branches": sum(not row["success"] for row in children.values()),
        "total": len(combined_rows),
        "counts_per_task": dict(per_task),
    }
