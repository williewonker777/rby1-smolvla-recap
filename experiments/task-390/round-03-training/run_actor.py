"""Prospective isolated actor overlay; waits for sealed data, critic and teacher cache."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

from capacity import E, HERE, TRAIN, bound_contract, digest, verify_append

W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
N = E / "next-round"
RETENTION = HERE / "retention"
STOCK_OBSERVER = N / "diagnostic/frame-intake"
sys.path[:0] = [str(d) for d in (RETENTION, STOCK_OBSERVER, E / "code/train-lib", E / "code",
                                  P / "vla_lab/scripts", P / "scripts")]
from anchored_update import WEIGHT, attach

BASE = E / "anchor-ready/deploy/pretrained_model"
B0 = W / "runs/B0-oracle-25000/checkpoints/025000/pretrained_model"
ANCHOR = E / "anchor-ready/actor_run.json"
BASE_SHA = "f511d2dcbd2b859e6f64b018ff9eb6cffa1864e6a460c272768d052bc28eac2f"
CORPUS = HERE / "corpus.json"
PRIMARY_VALUE = HERE / "primary-value"
FIXED_EQUAL_VALUE = HERE / "fixed-equal-value"
SELECTION = HERE / "actor-value-choice.json"
REPLAY = W / "datasets/vla_lab/merged/RBY1-T1-T10-RECAP-MIXED"
REG = HERE / "actor-contract.json"
SMOKE = HERE / "actor-smoke-audit.json"
ROLES = {"smoke": (16, 4), "train": (1500, 100)}
VALUE_GATES = frozenset((
    "full_cohort", "common_macro_mae", "common_failure_tail_mae", "common_failure_tail_bias",
    "t1_support", "task_classes", "legal_support", "failed_terminal", "oof_constant_gate",
))


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def norm_files(model):
    result = {}
    for tag, pattern in (("norm", "policy_preprocessor*normalizer*.safetensors"),
                         ("unnorm", "policy_postprocessor*unnormalizer*.safetensors")):
        files = list(model.glob(pattern))
        need(len(files) == 1, "missing canonical normalization " + tag)
        result[tag] = digest(files[0])
    return result


def static_paths():
    return [
        Path(__file__), HERE / "anchored_update.py", HERE / "run_anchored.bash", HERE / "verify_actor_stage.py",
        HERE / "capacity.py", HERE / "capacity-contract.json", HERE / "build_corpus.py",
        RETENTION / "cache_production.py", RETENTION / "nominal_cache.py", RETENTION / "reconcile_v1.py",
        N / "diagnostic/nominal-retention/flow_anchor.py", STOCK_OBSERVER / "clock_observer.py",
        E / "code/train-lib/iter_recap_specialist.py", E / "code/training-seal.sha256",
        E / "runstage.bash", E / "code/canonical_deploy.py", E / "code/smoke_deploy.py",
        W / "lerobot/src/lerobot/scripts/lerobot_train.py",
        W / "lerobot/src/lerobot/configs/policies.py",
        W / "lerobot/src/lerobot/policies/smolvla/configuration_smolvla.py",
        W / "learena/lib/python3.11/site-packages/accelerate/optimizer.py",
        W / "train-env.bash", P / "run_python.sh",
    ]


def value_choice(corpus):
    """Recognize one selected train-only value method, never a nonpassing fit."""
    primary_file = PRIMARY_VALUE / "fit-receipt.json"
    primary = load(primary_file)
    need(primary["manifest_sha256"] == digest(CORPUS) and type(primary["passed"]) is bool
         and set(primary["checks"]) == VALUE_GATES and all(type(v) is bool for v in primary["checks"].values())
         and primary["passed"] is all(primary["checks"].values()), "unsettled primary value method")
    if primary["passed"]:
        root, method = PRIMARY_VALUE, "primary"
        need(not (FIXED_EQUAL_VALUE / "selection.json").exists(), "contradictory selected value methods")
    else:
        root, method = FIXED_EQUAL_VALUE, "fixed_equal_prior_ensemble_and_fresh"
        original_proof = load(PRIMARY_VALUE / "verification.json")
        need(original_proof["fit_receipt_sha256"] == digest(primary_file)
             and original_proof["eligible_for_round3_training"] is False
             and original_proof["verified_episodes"] == len(corpus["episodes"])
             and all(original_proof[k] is True for k in
                     ("exact_gates", "exact_reconstructed_labels", "exact_projected_predictions"))
             and not any((PRIMARY_VALUE / n).exists() for n in ("selection.json", "value-labels.npz", "value-report.json")),
             "fixed equal value method requires an independently verified scientific rejection")
    selection_path = root / "selection.json"
    choice = load(selection_path)
    selection_files = {"fit_receipt": root / "fit-receipt.json", "report": root / "value-report.json",
                       "labels": root / "value-labels.npz", "verification": root / "verification.json"}
    binding = {name: {"path": str(path), "sha256": digest(path)} for name, path in selection_files.items()}
    need(choice["kind"] == "round03-verified-train-value-choice-v1" and choice["method"] == method
         and choice["corpus_sha256"] == digest(CORPUS) and choice["selected_files"] == binding
         and choice["no_policy_screen_used"] is True
         and (choice["no_fallback"] is True if primary["passed"] else
              choice["no_adaptive_weight"] is True and choice["primary_rejection_fit_receipt_sha256"] == digest(primary_file)),
         "unverified critic selection")
    fit, report, proof = (load(selection_files[k]) for k in ("fit_receipt", "report", "verification"))
    need(fit["passed"] is True and set(fit["checks"]) == VALUE_GATES and all(v is True for v in fit["checks"].values())
         and report["viable"] is True and report["eligible_for_round3_training"] is True
         and proof["eligible_for_round3_training"] is True and proof["verified_episodes"] == len(corpus["episodes"])
         and all(proof[k] is True for k in ("exact_gates", "exact_reconstructed_labels", "exact_projected_predictions"))
         and report["manifest_sha256"] == digest(CORPUS) and report["labels_sha256"] == digest(selection_files["labels"])
         and proof["fit_receipt_sha256"] == binding["fit_receipt"]["sha256"]
         and proof["value_report_sha256"] == binding["report"]["sha256"] and proof["labels_sha256"] == binding["labels"]["sha256"],
         "invalid critic proof")
    return {"kind": "round03-selected-actor-value-binding-v1", "train_only": True, "method": method,
            "value_source_selection_path": str(selection_path), "value_source_selection_sha256": digest(selection_path),
            "primary_fit_receipt_sha256": digest(primary_file), "value_files": binding, "corpus_sha256": digest(CORPUS)}


def production_corpus():
    contract, prior = bound_contract()
    corpus = load(CORPUS)
    cap = verify_append(prior["episodes"], corpus["episodes"], contract["capacity"])
    need(corpus["kind"] == "round03-audited-cumulative-train-corpus-v1"
         and corpus["production_complete"] is True and corpus["diagnostic_only"] is False
         and corpus["capacity_verified"] == cap and cap["latest_actor_positive_branches"] > 0
         and corpus["capacity_contract_sha256"] == digest(HERE / "capacity-contract.json"),
         "not a genuine completed R4 recovery corpus")
    return contract, corpus


def adopt_value():
    _, corpus = production_corpus()
    choice = value_choice(corpus)
    if SELECTION.exists():
        need(load(SELECTION) == choice, "accepted actor value changed")
    else:
        need(not REG.exists() and not any((HERE / f"actor-{role}-raw").exists() for role in ROLES),
             "cannot change value inputs after actor registration")
        save(SELECTION, choice)
    return choice


def accepted_cache():
    import cache_production as cp

    index = load(cp.DEFAULT_OUTPUT / "cache-index.json")
    if "filesystem_timestamp_reconciliation" in index:
        need(index["filesystem_timestamp_reconciliation"] == "exact-three-receipt-mtime-v1",
             "unrecognized cache timestamp reconciliation")
        import reconcile_v1
        return reconcile_v1.load_complete(cp.DEFAULT_OUTPUT)
    return cp.load_complete(cp.DEFAULT_OUTPUT)


def inputs():
    need(CORPUS.is_file() and SELECTION.is_file(), "wait for complete training corpus and passing critic selection")
    contract, corpus = production_corpus()
    choice = value_choice(corpus)
    need(load(SELECTION) == choice, "changed accepted actor value binding")
    cache = accepted_cache()
    method = contract["actor"]
    need(method["retention_weight"] == WEIGHT == cache["schedule"]["coefficient"] == .1
         and method["aux_draws_separately_accounted"] == 3000 and cache["index"]["count"] == 1500
         and method["no_stock_sampler_change"] is True, "retention method drift")
    anchor = load(ANCHOR)
    need(anchor["stage"] == "anchor" and anchor["model_sha256"] == digest(BASE / "model.safetensors") == BASE_SHA
         and norm_files(BASE) == norm_files(B0), "changed conditioned anchor or robot normalization")
    refs = {
        "kind": "round03-fixed-retention-actor-overlay-v1",
        "training_corpus": {"path": str(CORPUS), "sha256": digest(CORPUS)},
        "value_selection_sha256": digest(SELECTION), "value_files": choice["value_files"], "value_method": choice["method"],
        "cached_schedule_sha256": cache["index"]["schedule_sha256"],
        "cache_index_sha256": digest(cache["root"] / "cache-index.json"),
        "anchor_receipt_sha256": digest(ANCHOR),
        "anchor_model_sha256": BASE_SHA, "canonical_norm": norm_files(B0),
        "source_sha256": {str(path): digest(path) for path in static_paths()},
        "roles": {mode: {"updates": size[0], "warmup": size[1]} for mode, size in ROLES.items()},
        "ordinary_task_sampler_unchanged": True, "auxiliary_weight": WEIGHT, "no_evaluation_use": True,
    }
    return refs, corpus, cache


class Provider:
    """Positive prompt dataset whose physical view must equal the frozen teacher cache."""

    def __init__(self, cache):
        self.cache, self.processor, self.device = cache, None, None

    def __call__(self, index, device):
        import cache_production as cp
        import nominal_cache as nc
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

        if self.processor is None:
            cfg = PreTrainedConfig.from_pretrained(str(B0), local_files_only=True)
            need(isinstance(cfg, SmolVLAConfig), "frozen reference config is not SmolVLA")
            self.processor = make_pre_post_processors(
                cfg, pretrained_path=str(B0), preprocessor_overrides={"device_processor": {"device": str(device)}}
            )[0]
            self.device = str(device)
        need(str(device) == self.device, "auxiliary process device changed")
        step = cp.step_record(self.cache, index)
        schedule, entries = self.cache["schedule"], step["entries"]
        raw = nc.raw_batch(schedule, entries)
        raw["task"] = [prompt + "\nAdvantage: positive" for prompt in raw["task"]]
        b = nc.model_batch(self.processor, raw)
        fields = nc.cache_load(step["path"], step["receipt"], schedule, entries, b)
        return b, fields, dict(step["receipt"], update=index, entries=[r["index"] for r in entries])


def stage_label(mode):
    need(mode in ROLES, "invalid actor role")
    return f"round03-anchor-{mode}"


def require_meter(mode):
    label = stage_label(mode)
    prefix = E / "logs" / label
    command_file = prefix.with_name(label + "-command.txt")
    usage = prefix.with_name(label + "-usage.json")
    command = ["./run_python.sh", "-B", str(Path(__file__).resolve()), mode]
    need(shlex.split(command_file.read_text()) == ["train"] + command and not usage.exists(),
         "require fresh immutable metered actor command")
    pid, runner, meter = os.getppid(), False, False
    lock = W / "human-correction-study/locks/simulator.lock"
    while pid > 1:
        proc = Path("/proc") / str(pid)
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        if str(E / "runstage.bash").encode() in argv and label.encode() in argv:
            runner = (proc / "fd/8").resolve() == lock.resolve()
        if b"vla_lab/scripts/meter_human_study.py" in argv and str(prefix).encode() in argv:
            meter = True
        pid = int(next(r.split()[1] for r in (proc / "status").read_text().splitlines() if r.startswith("PPid:")))
    need(runner and meter, "missing real simulator mutex and meter ancestors")


def actor_run(mode, corpus, cache, refs):
    import iter_recap_specialist as specialist
    from lerobot.scripts import lerobot_train
    from clock_observer import audit_receipt, instrument_draw_counter
    from nominal_cache import student_term

    require_meter(mode)
    output = HERE / f"actor-{mode}-raw"
    need(not output.exists(), "will not retry or overwrite a prior actor execution")
    steps, warmup = ROLES[mode]
    files = refs["value_files"]
    a = SimpleNamespace(base=BASE, replay=REPLAY, output=output, corpus=CORPUS, labels=Path(files["labels"]["path"]),
                        value_report=Path(files["report"]["path"]), anchor_receipt=ANCHOR,
                        steps=steps, warmup=warmup, lr=8e-6)
    with attach(specialist, lerobot_train, instrument_draw_counter, Provider(cache), student_term, steps) as wrapped:
        specialist.run(a)
    run = load(output / "actor_run.json")
    frame = audit_receipt({e["episode_index"]: e for e in corpus["episodes"]}, run)
    need(frame["draws"] == steps * 16 and not run["model_sha256"] == BASE_SHA, "stock counted update did not change weights")
    latest = [e for e in corpus["episodes"] if e["seed"] in TRAIN and e.get("correction_verified") is True]
    counts = run["optimizer_consumed_counts"]
    draws = sum(counts.get(f"verified_episode:{e['episode_index']}", 0) for e in latest)
    need(mode == "smoke" or draws > 0, "policy never consumed actual new successful recovery")
    save(output / "retention-overlay-receipt.json", {
        "kind": "round03-physical-recap-retention-outputs-v1", "mode": mode,
        "actor_contract_sha256": digest(REG), "stock_actor_receipt_sha256": digest(output / "actor_run.json"),
        "auxiliary": wrapped.receipt(), "main_frames": frame, "latest_successful_recovery_draws": draws,
        "latest_successful_recoveries": len(latest), "no_evaluation_claim": True,
    })
    print(f"ANCHOR_OVERLAY_{mode.upper()} actor={steps * 16} auxiliary={steps * 2} latest_verified={draws}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("check", "register", "verify", "adopt-value", *ROLES))
    op = parser.parse_args().op
    if op == "adopt-value":
        print("ACCEPTED_VALUE", adopt_value()["method"], digest(SELECTION))
        return
    if op in ROLES:
        require_meter(op)
    refs, corpus, cache = inputs()
    if op == "check":
        print("READY_ACTOR_INPUTS_ONLY_NO_WRITE")
    elif op == "register":
        need(not REG.exists() and not any((HERE / f"actor-{m}-raw").exists() for m in ROLES), "not a fresh actor")
        save(REG, dict(refs, created_ns=time.time_ns()))
    else:
        r = load(REG)
        need(r == dict(refs, created_ns=r["created_ns"]), "actor registration drift")
        if op == "verify":
            print("VERIFIED_ACTOR_INPUTS_ONLY")
        else:
            if op == "train":
                from verify_actor_stage import smoke_ready
                smoke_ready()
            actor_run(op, corpus, cache, refs)


if __name__ == "__main__":
    main()
