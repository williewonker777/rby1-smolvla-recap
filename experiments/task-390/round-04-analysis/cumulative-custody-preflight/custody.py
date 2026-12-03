"""Read-only full-cohort custody and capacity checks. Never writes a corpus or contract."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
C947 = E / "round-03-training/corpus.json"
C947_SHA = "d414d1808f56b30f3aa9f31a0fb00d01d238931096292956402cafe5d307ea49"
C874_SHA = "91e902b686f8be693a1f96e54d67c6f0751774d44d922449c8d21952aa70e3de"
TASKS = tuple(f"T{i}" for i in range(1, 11))
sys.path[:0] = [str(E / "next-round/code")]
from round2_corpus import child_record, validate_physical, verify_dependencies, video_hashes
from build_recap_mixed import rollout_records


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def lane(round_number):
    need(round_number in (3, 4), "unknown fixed TRAIN lane")
    if round_number == 3:
        root = E / "round-03-repairs"
        expected = "3f2d267a3163742b92d68bf34ff983b7839c32ad43db290c7e9b1a7cf11d5424"
    else:
        root = E / "round-04-replays"
        expected = "c6844ce9391c5d5f9a694dc76d3cdd577eed00660a6a14453f643dfc24ad6415"
    need(sha(root / "repair.py") == expected, "frozen physical verifier changed")
    if round_number == 4:
        need(sha(root / "clock_t1.py") == "d04990591d365be50bfe378e5b583089c3322fc3c253f48a06d3ca4f5b53bc06",
             "frozen native route source changed")
        sys.path.insert(0, str(root))
    return module(root / "repair.py", f"custody_physical_round{round_number}")


def audit_physical_route(r, number, child, parent, pm, task, seed, scope):
    """Select the registered independent verifier, never the historical default for a new native route."""
    if number == 3:
        need("native_clock_replacement" not in scope, "unexpected archived route authority")
        return r.physical_record(child, parent, pm, task, seed, scope["behavior_policy"])
    need(number == 4 and "native_clock_replacement" in scope,
         "new native route requires explicit bound authority")
    need(scope["native_clock_replacement"] == r.clock_t1.bindings(), "native route proof drift")
    proof = r.audit_physical(child, parent, pm, task, seed, scope)
    if (task, seed) == r.clock_t1.KEY:
        need("native_clock_route" in proof, "missing independent native route audit")
    else:
        need("native_clock_route" not in proof, "native route leaked into another family")
    return proof


def sealed_material(number):
    """No freshness authorization or official-evaluation reads, even indirectly."""
    acq = E / f"round-0{number}-acquisition"
    rep = E / ("round-03-repairs" if number == 3 else "round-04-replays")
    cohort_path, index_path = acq / "full-train-cohort.json", rep / "repair-index.json"
    scope_path = rep / ("repair-contract.json" if number == 3 else "replay-scope.json")
    # Do not inspect incomplete live receipts, intents, episodes or outputs.
    need(all(p.is_file() for p in (cohort_path, index_path, scope_path)),
         "requires complete sealed acquisition AND replay index; live data not read")
    cohort, index = load(cohort_path), load(index_path)
    need(cohort.get("rollouts_complete") is True and index.get("complete") is True,
         "requires complete original TRAIN cohort and replay")
    r = lane(number); a = r.acquisition
    reg, scope = load(a.REG), load(scope_path)
    prefix = f"round0{number}"
    need(reg["kind"] == prefix + f"-r{number+1}-train-acquisition-v1"
         and reg["split"] == "train" and reg["has_scripted_interventions"] is False
         and reg["human_control"] is False and reg["eligible_for_policy_evaluation"] is False
         and reg["output"] == str(a.OUTPUT)
         and reg["model_sha256"] == a.MODEL_SHA and reg["evaluation_tree_sha256"] == a.TREE_SHA
         and reg["behavior_policy"] == a.behavior_policy()
         and reg["source_sha256"] == a.source_hashes()
         and reg["horizons"] == load(E / "fixtures/eval_horizons.json")
         and reg["fixed_control"] == dict(fps=15,chunk_size=50,n_action_steps=50,
                                         success_rule="success_original",device="cuda:0")
         and reg["seed_population"] == {t:list(a.SEEDS) for t in TASKS},
         "frozen TRAIN acquisition binding differs")
    need(all(sha(p) == h for p,h in reg["prior_declarations_sha256"].items()),
         "prior immutable declarations changed")
    need(scope["kind"] == prefix + f"-r{number+1}-baseline-physical-repairs-v1"
         and scope["cohort_sha256"] == sha(cohort_path)
         and scope["acquisition_registration_sha256"] == sha(a.REG)
         and scope["source_sha256"] == r.source_hashes()
         and scope["behavior_policy"] == reg["behavior_policy"]
         and scope["model_sha256"] == a.MODEL_SHA and scope["output"] == str(r.OUTPUT)
         and scope["max_replays_per_failed_parent"] == 1 and scope["no_reset_after_takeover"] is True
         and scope["baseline_recipes_unchanged"] is True and scope["human_control"] is False
         and scope["evaluation_use"] is False and scope["source"] == "scripted_recovery",
         "frozen replay scope differs")
    rows = r.cohort_rows()
    need(scope["decisions"] == r.decisions(rows), "failure population changed")
    joined = []
    expected_receipts = {str(acq / "receipts" / f"{t}.json") for t in TASKS}
    need(set(scope["acquisition_receipts_sha256"]) == expected_receipts, "missing sealed parent receipts")
    for task in TASKS:
        receipt_path = acq / "receipts" / f"{task}.json"
        expected = dict(kind=prefix+"-sealed-train-task-v1", registration_sha256=sha(a.REG),
                        task=task,meter=a.meter_evidence(task,reg),episodes=a.inspect_task(task,reg))
        need(expected == load(receipt_path)
             and sha(receipt_path) == scope["acquisition_receipts_sha256"][str(receipt_path)],
             "original metered parent receipt did not reconstruct")
        joined.extend(expected["episodes"])
    need(joined == cohort["episodes"], "cohort order or actual provenance changed")
    need(index["kind"] == prefix + f"-r{number+1}-baseline-physical-interventions-v1"
         and index["valid_latest_behavior_rollouts"] == 50
         and index["latest_cohort_sha256"] == index["cohort_sha256"] == sha(cohort_path)
         and index["latest_repair_registration_sha256"] == index["repair_registration_sha256"] == sha(scope_path)
         and index["evaluation_use"] is False and index["no_training_started"] is True,
         "replay index binding differs")
    audits = index["records"]
    expected_keys = [(d["task"],d["seed"]) for d in scope["decisions"] if d["run_teacher"]]
    need([(q["task"],q["seed"]) for q in audits] == expected_keys, "missing/reordered/extra failed-parent result")
    for q in audits:
        task,seed=q["task"],q["seed"]
        parent,pm=r.parent_for(scope,rows,task,seed)
        meter,started=r.meter_evidence(task,seed,scope)
        child=r.OUTPUT/"train"/task/f"seed-{seed}"
        need(started["parent_manifest_sha256"] == sha(parent/"manifest.json")
             and (child/"manifest.json").stat().st_mtime_ns >= started["started_unix_ns"],
             "replay predates physical intent")
        actual=dict(kind=prefix+f"-r{number+1}-baseline-physical-audit-v1",
                    registration_sha256=sha(scope_path),repair_registration_sha256=sha(scope_path),
                    meter=meter,**audit_physical_route(r,number,child,parent,pm,task,seed,scope))
        need(actual == q == load(r.record_path("audits",task,seed)),
             "replay eligibility/prefix/actual target/terminal/frames did not reconstruct")
    for key,field in (("corrected_successes","actor_positive_eligible"),):
        need(index[key] == sum(q[field] for q in audits), "changed-success count differs")
    need(index["failed_changed_teacher"] == sum(q["disposition"]=="critic_only" for q in audits)
         and index["excluded_no_takeover"] == sum(q["disposition"]=="excluded_no_takeover" for q in audits),
         "failed/no-takeover ledger differs")
    return a,reg,joined,audits,dict(cohort_sha256=sha(cohort_path),index_sha256=sha(index_path),
                                  acquisition_registration_sha256=sha(a.REG),replay_scope_sha256=sha(scope_path))


def parent_record(receipt, registration, a):
    task,seed=receipt["task"],receipt["seed"]
    root=Path(receipt["episode_dir"]).resolve()
    need(root == a.OUTPUT/"train"/task/f"seed-{seed}" and receipt["split"]=="train"
         and task in TASKS and type(seed) is int and seed in a.SEEDS, "wrong physical parent")
    row, = rollout_records(root,task,seed,registration["horizons"][task])
    need(row["success"] is receipt["original_success"] and row["numeric_sha256"]==receipt["numeric_sha256"]
         and row["policy_sha256"] == registration["behavior_policy"]["sha256"]
         and row["preterminal_actions"]==receipt["actions"] and row["n_action_steps"]==50,
         "original parent record mismatch")
    row.pop("terminal_source")
    row.update(dataset_root=str(root/"dataset"),physical_episode_index=0,row_start=0,
               family=f"{task}:{seed}",actor_start=0,calibration=True,
               terminal_path=str(root/"terminal_observation.npz"),video_sha256=video_hashes(root/"dataset"))
    return row


def verify_ledger(prior, combined, seeds, expected_changed_keys):
    """Pure guard: never selects/drops a branch to fit a cap."""
    n=len(prior)
    order=[(t,s) for t in TASKS for s in seeds]
    need([(e["task"],e["seed"]) for e in combined[n:n+len(order)]]==order
         and all(e["source"]=="autonomous" for e in combined[n:n+len(order)])
         and [(e["task"],e["seed"]) for e in combined[n+len(order):]]==list(expected_changed_keys),
         "new parent/child source row order changed")
    need(combined[:n] == [dict(row,calibration=False) for row in prior],
         "discarded, reordered, or changed original corpus")
    need(all(type(e["episode_index"]) is int and e["episode_index"]==i for i,e in enumerate(combined)),
         "global row order changed")
    parents,children={},{}
    old={e["family"] for e in prior}
    for e in combined[n:]:
        task,seed=e["task"],e["seed"];key=(task,seed)
        need(task in TASKS and type(seed) is int and seed in seeds
             and e["family"]==f"{task}:{seed}" and e["family"] not in old
             and type(e["success"]) is bool, "wrong/new duplicate family or outcome")
        if e["source"]=="autonomous":
            need(key not in parents and e["calibration"] is True and e["actor_start"]==0,
                 "duplicate/noncalibration autonomous parent")
            parents[key]=e
        else:
            need(e["source"]=="scripted_recovery" and key not in children
                 and e["calibration"] is False and e["correction_verified"] is e["success"]
                 and type(e["actor_start"]) is int and 0<e["actor_start"]<e["preterminal_actions"],
                 "duplicate/unverified/no-takeover changed branch")
            children[key]=e
    need(set(parents)=={(t,s) for t in TASKS for s in seeds}, "incomplete balanced new originals")
    need(set(children)==set(expected_changed_keys), "dropped or added a genuine changed branch")
    need(all(k in parents and parents[k]["success"] is False
             and parents[k]["numeric_sha256"] != c["numeric_sha256"] for k,c in children.items()),
         "teacher branch not bound to actual distinct failed family")
    return dict(prior_retained=n, latest_parents=len(parents),changed_branches=len(children),
                actor_positive_branches=sum(c["success"] for c in children.values()),
                value_only_branches=sum(not c["success"] for c in children.values()),
                total=len(combined),counts_per_task=dict(Counter(e["task"] for e in combined)))


def capacity_report(ledger, inherited):
    counts=ledger["counts_per_task"]
    excess={t:n-inherited["max_per_task_by_registered_new_rows"][t] for t,n in counts.items()
            if n>inherited["max_per_task_by_registered_new_rows"][t]}
    return dict(required_total=ledger["total"],required_per_task=counts,
                inherited_global_limit=inherited["unchanged_global_limit"],
                inherited_round03_specific_total_bound=inherited["round03_max_total_from_registered_sources"],
                global_excess=max(0,ledger["total"]-inherited["unchanged_global_limit"]),
                per_task_excess=excess,
                explicit_new_capacity_contract_required=True,
                automatic_enrollment_authorized=False)


def authorize_capacity(contract, report, bindings):
    need(contract is not None, "explicit separately supplied new capacity contract required; no enrollment")
    need(contract["kind"]=="round04-cumulative-capacity-authorization-v1"
         and contract["bindings"]==bindings and contract["no_prior_trajectory_deletion"] is True
         and contract["all_latest_parents_and_changed_branches"] is True
         and contract["max_distinct_changed_branches_per_parent"]==1
         and contract["latest_parents_per_task"]==5, "wrong cumulative capacity authority")
    limit=contract["max_train_episodes"];tasks=contract["max_per_task"]
    need(type(limit) is int and limit>=report["required_total"] and set(tasks)==set(TASKS)
         and all(type(tasks[t]) is int and tasks[t]>=report["required_per_task"][t] for t in TASKS),
         "explicit new capacity insufficient")


def assemble_in_memory(number):
    prior_path=E/"next-round/corpus.json" if number==3 else C947
    expected=C874_SHA if number==3 else C947_SHA
    need(sha(prior_path)==expected, "historical corpus drift")
    a,reg,parents,repairs,bindings=sealed_material(number)
    prior=load(prior_path);verify_dependencies();validate_physical(prior)
    combined=[dict(e,calibration=False) for e in prior["episodes"]]
    instructions={e["task"]:e["instruction"] for e in prior["episodes"] if e["source"]=="oracle"}
    for receipt in parents:
        row=parent_record(receipt,reg,a)
        need(row["instruction"]==instructions[row["task"]],"changed original task text")
        combined.append(dict(row,episode_index=len(combined)))
    excluded=[]
    for audit in repairs:
        row=child_record(audit,combined)
        if row is None:
            need(audit["critic_eligible"] is False and audit["actor_positive_eligible"] is False,
                 "no takeover enrollment")
            excluded.append((audit["task"],audit["seed"]))
        else:
            combined.append(dict(row,episode_index=len(combined)))
    ledger=verify_ledger(prior["episodes"],combined,a.SEEDS,
                         [(r["task"],r["seed"]) for r in repairs if r["cut"] is not None])
    validate_physical(dict(episodes=combined[len(prior["episodes"]):]))
    return combined,ledger,dict(bindings,prior_corpus_sha256=expected),excluded


def inherited_capacity():
    path=E/"round-03-training/capacity-contract.json"
    need(sha(C947)==C947_SHA and sha(path)==load(C947)["capacity_contract_sha256"],
         "old fixed capacity contract drift")
    cap=load(path)["capacity"]
    need(cap["unchanged_global_limit"]==1000 and set(cap["max_per_task_by_registered_new_rows"])==set(TASKS),
         "original inherited limits changed")
    return cap


def archived_witness():
    combined,ledger,bindings,excluded=assemble_in_memory(3)
    need(sha(C947)==C947_SHA and combined==load(C947)["episodes"], "archived full C947 reconstruction differs")
    inherited=inherited_capacity()
    before=Counter(e["task"] for e in combined)
    # Arithmetic only: no current incomplete R5 rows are opened.
    floor=dict(total=len(combined)+50,counts_per_task={t:before[t]+5 for t in TASKS})
    return dict(kind="read-only-archived-c947-custody-witness-v1",archived_ledger=ledger,
                exact_all_947_row_reconstruction=True,bindings=bindings,excluded_no_takeover=excluded,
                next_round_minimum_with_50_parents_only=capacity_report(floor,inherited),
                all_50_worst_case_changed_branches_total=len(combined)+100,
                future_physical_data_read=False,output_corpus_written=False,contract_created=False,
                authority_for_new_training=False)


def future_preflight(contract_path=None):
    combined,ledger,bindings,excluded=assemble_in_memory(4)
    inherited=inherited_capacity()
    report=capacity_report(ledger,inherited)
    if contract_path is not None:
        authorize_capacity(load(contract_path),report,bindings)
    return dict(kind="read-only-completed-round04-cumulative-custody-v1",ledger=ledger,bindings=bindings,
                capacity=report,excluded_no_takeover=excluded,
                explicit_capacity_verified=contract_path is not None,
                output_corpus_written=False,training_or_enrollment_performed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("archive-witness","future-preflight"))
    p.add_argument("--capacity-contract",type=Path)
    args=p.parse_args()
    need(args.mode=="future-preflight" or args.capacity_contract is None,"archive cannot accept future authority")
    result=archived_witness() if args.mode=="archive-witness" else future_preflight(args.capacity_contract)
    print(json.dumps(result,indent=2,sort_keys=True))
