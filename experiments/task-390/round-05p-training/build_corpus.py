"""Round05 cumulative TRAIN corpus under the TASK-387 episode cap (copy of Round04 with new inputs).

Inputs: the sealed Round04 corpus, the sealed 50 P1 TRAIN originals
(round-05p-acquisition/full-train-cohort.json) and the audited replay index
(round-05p-replays/repair-index.json).

Rules
- Keep every oracle demo, every prior autonomous parent that has a replay
  child, and every prior replay child unchanged except `calibration=False`.
- Append the 50 P1 originals (the only calibrators) and every replay child
  that has a real teacher takeover. A failed changed child is critic-only
  (correction_verified=False); a no-takeover replay is excluded.
- Cap: at most 100 episodes per task (so at most 1,000 in total). When a task
  is over the cap, drop that task's autonomous rollouts that have no replay
  child, lowest TRAIN seed first (the B0-era 4000-4019 go first). Outcome is
  never used to choose what is dropped.
- Episode indices are renumbered 0..N-1; `prior_index` maps each kept prior row
  to its Round04 index so that existing value features can be rebound.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
ACQ = E / "round-05p-acquisition"
REP = E / "round-05p-replays"
PRIOR = E / "round-04-training/corpus.json"
OUT = HERE / "corpus.json"
sys.path[:0] = [str(E / "next-round/code"), str(E / "code/train-lib"), str(P / "vla_lab/scripts"), str(P / "scripts")]

from build_recap_mixed import rollout_records  # noqa: E402
from iter_recap_corpus import video_hashes  # noqa: E402
from round2_corpus import child_record, validate_physical, verify_dependencies  # noqa: E402

TASKS = tuple(f"T{i}" for i in range(1, 11))
SEEDS = tuple(range(4045, 4050))
EVICTABLE = range(4000, 4045)
CAP_TASK = 100
CAP_TOTAL = 1000
PRIOR_SHA = "457e056ab6526afa4c7ae8a1aa787c3da5890636191931b3fcf463104d4ed54b"  # sealed Round04 corpus (C978)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def artifact_tree(folder):
    files = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    need(files, "empty physical episode")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def parents():
    cohort = read(ACQ / "full-train-cohort.json")
    need(cohort["kind"] == "sealed-next-recap-train-cohort-v1" and cohort["rollouts_complete"] is True
         and cohort["has_scripted_interventions"] is False
         and cohort["registration_sha256"] == sha(ACQ / "registration.json"), "unsealed P1 cohort")
    rows = cohort["episodes"]
    need(len(rows) == 50 and {(r["task"], r["seed"]) for r in rows} == {(t, s) for t in TASKS for s in SEEDS},
         "P1 cohort is not the balanced 50")
    registration = read(ACQ / "registration.json")
    horizons = read(E / "fixtures/eval_horizons.json")
    out = []
    for receipt in rows:
        task, seed = receipt["task"], receipt["seed"]
        root = (ACQ / "autonomous/train" / task / f"seed-{seed}").resolve()
        need(Path(receipt["episode_dir"]).resolve() == root and receipt["split"] == "train"
             and receipt["behavior_policy_sha256"] == registration["behavior_policy"]["sha256"],
             f"wrong parent scope {task}/{seed}")
        for name, key in (("manifest.json", "manifest_sha256"), ("execution.npz", "execution_sha256"),
                          ("terminal_observation.npz", "terminal_sha256")):
            need(sha(root / name) == receipt[key], f"parent artifact changed {task}/{seed} {name}")
        need(artifact_tree(root) == receipt["artifact_tree_sha256"], f"parent tree changed {task}/{seed}")
        [row] = rollout_records(root, task, seed, horizons[task])
        need(row["success"] is receipt["original_success"] and row["preterminal_actions"] == receipt["actions"]
             and row["numeric_sha256"] == receipt["numeric_sha256"]
             and row["policy_sha256"] == receipt["behavior_policy_sha256"] and row["n_action_steps"] == 50,
             f"parent outcome/controls differ {task}/{seed}")
        row.pop("terminal_source")
        row.update(dataset_root=str(root / "dataset"), physical_episode_index=0, row_start=0,
                   family=f"{task}:{seed}", actor_start=0, calibration=True,
                   terminal_path=str(root / "terminal_observation.npz"), video_sha256=video_hashes(root / "dataset"))
        out.append(row)
    return cohort, out


def replay_records(cohort_rows):
    index = read(REP / "repair-index.json")
    need(index["kind"] == "round05p-p1-baseline-physical-interventions-v1" and index["complete"] is True
         and index["latest_cohort_sha256"] == sha(ACQ / "full-train-cohort.json")
         and index["latest_repair_registration_sha256"] == sha(REP / "replay-scope.json"), "incomplete replay index")
    failed = {(r["task"], r["seed"]) for r in cohort_rows if r["success"] is False}
    keys = [(r["task"], r["seed"]) for r in index["records"]]
    need(len(keys) == len(set(keys)) and set(keys) == failed, "replay index must cover each failed parent once")
    for audit in index["records"]:
        need(audit == read(REP / "audits" / f"{audit['task']}-{audit['seed']}.json"), "audit file differs from index")
        need(audit["source"] == "scripted_recovery" and audit["verified_only_for_train"] is True
             and audit["actor_positive_eligible"] is (audit["cut"] is not None and audit["original_success"]),
             "replay eligibility mismatch")
    return index["records"]


def build():
    need(not OUT.exists(), "refuse to overwrite an existing corpus")
    verify_dependencies()
    need(PRIOR_SHA is not None and sha(PRIOR) == PRIOR_SHA, "prior Round04 corpus changed")
    prior = read(PRIOR)
    cohort, new_parents = parents()
    replays = replay_records(new_parents)

    rows = []
    for i, e in enumerate(prior["episodes"]):
        need(e["episode_index"] == i, "prior corpus indices not canonical")
        rows.append(("prior", i, dict(e, calibration=False)))
    for r in new_parents:
        rows.append(("r6", None, r))
    episodes_so_far = [r for _, _, r in rows]
    excluded = []
    for audit in replays:
        child = child_record(audit, episodes_so_far)
        if child is None:
            excluded.append(dict(reason="no teacher takeover", task=audit["task"], seed=audit["seed"],
                                 trace_path=audit["child"]))
            continue
        rows.append(("r6-replay", None, child))
        episodes_so_far.append(child)

    families_with_child = {r["family"] for _, _, r in rows if r["source"] == "scripted_recovery"}
    counts = Counter(r["task"] for _, _, r in rows)
    evicted = []
    for task in TASKS:
        over = counts[task] - CAP_TASK
        if over <= 0:
            continue
        pool = sorted((r["seed"], k) for k, (origin, _, r) in enumerate(rows)
                      if origin == "prior" and r["task"] == task and r["source"] == "autonomous"
                      and r["seed"] in EVICTABLE and r["family"] not in families_with_child)
        need(len(pool) >= over, f"{task}: not enough childless rollouts to meet the cap")
        for seed, k in pool[:over]:
            evicted.append(k)
    evicted_set = set(evicted)
    kept = [row for k, row in enumerate(rows) if k not in evicted_set]

    episodes, prior_index = [], {}
    for origin, old, r in kept:
        new = len(episodes)
        episodes.append(dict(r, episode_index=new))
        if origin == "prior":
            prior_index[str(new)] = old
    per_task = Counter(e["task"] for e in episodes)
    need(all(per_task[t] <= CAP_TASK for t in TASKS) and len(episodes) <= CAP_TOTAL, "cap violated")
    need(len({e["episode_index"] for e in episodes}) == len(episodes), "duplicate index")
    for e in episodes:
        if e["source"] == "scripted_recovery":
            ps = [x for x in episodes if x["family"] == e["family"] and x["source"] == "autonomous"]
            need(len(ps) == 1 and not ps[0]["success"] and e["actor_start"] > 0, "child without failed parent")
    calibrators = [e for e in episodes if e["calibration"]]
    need(len(calibrators) == 50 and all(e["source"] == "autonomous" and e["seed"] in SEEDS for e in calibrators),
         "calibration must be exactly the 50 P1 originals")
    new_rows = [e for e in episodes if str(e["episode_index"]) not in prior_index]
    validate_physical(dict(episodes=new_rows))

    evicted_rows = [rows[k][2] for k in sorted(evicted)]
    summary = dict(
        total=len(episodes), per_task=dict(sorted(per_task.items(), key=lambda x: int(x[0][1:]))),
        sources=dict(Counter(e["source"] for e in episodes)),
        new_parents=len(new_parents), new_parent_successes=sum(r["success"] for r in new_parents),
        new_children=len(new_rows) - len(new_parents),
        new_verified_corrections=sum(bool(e.get("correction_verified")) for e in new_rows),
        new_critic_only_children=sum(e["source"] == "scripted_recovery" and not e.get("correction_verified")
                                     for e in new_rows),
        excluded_no_takeover=len(excluded), evicted=len(evicted_rows),
        evicted_by_task=dict(Counter(r["task"] for r in evicted_rows)),
        verified_corrections_total=sum(bool(e.get("correction_verified")) for e in episodes))
    doc = dict(kind="round05p-capped-cumulative-train-corpus-v1", episodes=episodes, prior_index=prior_index,
               prior_corpus=str(PRIOR), prior_corpus_sha256=PRIOR_SHA,
               cohort_sha256=sha(ACQ / "full-train-cohort.json"), children_sha256=sha(REP / "repair-index.json"),
               excluded=excluded,
               evicted=[dict(task=r["task"], seed=r["seed"], success=r["success"], prior_index=k)
                        for k, r in zip(sorted(evicted), evicted_rows)],
               cap=dict(per_task=CAP_TASK, total=CAP_TOTAL, rule="drop lowest-seed autonomous rollouts "
                        "without replay children in tasks over the cap"),
               base_manifest_sha256=prior.get("base_manifest_sha256"), base_video_sha256=prior.get("base_video_sha256"),
               production_complete=True, diagnostic_only=False, latest_seeds=list(SEEDS), summary=summary)
    with OUT.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
