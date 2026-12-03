"""Independently reconcile completed actor optimizer, cache and save/reload receipts."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shlex

import run_actor as r
from clock_observer import audit_receipt


def material(mode):
    steps, _ = r.ROLES[mode]
    raw, ready = (r.HERE / f"actor-{mode}-{suffix}" for suffix in ("raw", "ready"))
    stock, overlay = (raw / name for name in ("actor_run.json", "retention-overlay-receipt.json"))
    parity, cpu = (ready / name for name in ("norm-parity.json", "cpu-smoke.json"))
    stock_d, overlay_d, parity_d, cpu_d = map(r.load, (stock, overlay, parity, cpu))
    label = r.stage_label(mode)
    meter_path = r.E / "logs" / f"{label}-usage.json"
    command_path = r.E / "logs" / f"{label}-command.txt"
    meter = r.load(meter_path)
    command = ["./run_python.sh", "-B", str((r.HERE / "run_actor.py").resolve()), mode]
    reg = r.load(r.REG)
    labels, values = (reg["value_files"][k] for k in ("labels", "report"))
    started = int(datetime.fromisoformat(meter["started"]).timestamp() * 1e9)
    r.need(meter["command"] == command and shlex.split(command_path.read_text()) == ["train"] + command
           and meter["exit_code"] == 0 and meter["error"] is None and meter["samples"] > 0
           and 0 < meter["device_peak_mib"] <= 15000
           and reg["created_ns"] <= started <= stock.stat().st_mtime_ns <= meter_path.stat().st_mtime_ns,
           "missing metered post-update proof")
    r.need(overlay_d["kind"] == "round03-physical-recap-retention-outputs-v1" and overlay_d["mode"] == mode
           and overlay_d["actor_contract_sha256"] == r.digest(r.REG)
           and overlay_d["stock_actor_receipt_sha256"] == r.digest(stock)
           and stock_d["initial_model_sha256"] == r.BASE_SHA and stock_d["steps"] == steps
           and stock_d["batch_size"] == 16 and stock_d["dropout"] == .3 and stock_d["lr"] == 8e-6
           and stock_d["manifest_sha256"] == r.digest(r.CORPUS) == reg["training_corpus"]["sha256"]
           and stock_d["labels_sha256"] == labels["sha256"] == r.digest(Path(labels["path"]))
           and stock_d["value_report_sha256"] == values["sha256"] == r.digest(Path(values["path"]))
           and reg["value_selection_sha256"] == r.digest(r.SELECTION)
           and 0 < stock_d["torch_reserved_peak_mib"] <= 7168,
           "stock optimizer run does not meet the fixed actor contract")
    rows = r.load(r.CORPUS)["episodes"]
    frames = audit_receipt({e["episode_index"]: e for e in rows}, stock_d)
    counts = stock_d["optimizer_consumed_counts"]
    r.need(frames == overlay_d["main_frames"] and frames["draws"] == steps * 16
           and not any(counts.get(f"episode:{e['episode_index']}", 0) for e in rows
                       if e["source"] == "scripted_recovery" and not e["correction_verified"]),
           "failed teacher reached the actual stock optimizer")
    latest_repair = [e for e in rows if e["seed"] in r.TRAIN and e.get("correction_verified") is True]
    took = sum(counts.get(f"verified_episode:{e['episode_index']}", 0) for e in latest_repair)
    r.need(took == overlay_d["latest_successful_recovery_draws"] and (mode == "smoke" or took > 0),
           "no actual latest corrective data intake")

    from cache_production import DEFAULT_OUTPUT, step_record
    cidx = DEFAULT_OUTPUT / "cache-index.json"
    r.need(reg["cache_index_sha256"] == r.digest(cidx), "changed frozen B0 cache")
    cache = {"root": DEFAULT_OUTPUT, "schedule": r.load(DEFAULT_OUTPUT / "schedule.json"), "index": r.load(cidx)}
    aux = overlay_d["auxiliary"]
    per = aux["actual_aux_update_records"]
    r.need(len(per) == aux["actor_completed_updates"] == steps and aux["auxiliary_draws"] == steps * 2
           and aux["coefficient"] == r.WEIGHT and aux["not_included_in_main_batch_size"] is True, "mixed auxiliary counts")
    reconstruction = []
    for i, record in enumerate(per):
        expected = step_record(cache, i)
        entry_ids = [e["index"] for e in expected["entries"]]
        a, b = expected["receipt"]["arrays_sha256"], expected["receipt"]["metadata_sha256"]
        r.need(record["update"] == i and record["entries"] == entry_ids
               and record["arrays_sha256"] == a and record["metadata_sha256"] == b
               and math.isfinite(record["loss_unweighted"]) and record["loss_unweighted"] >= 0,
               "not the exact per-update frozen auxiliary pair")
        reconstruction.append((i, entry_ids, a, b))
    calc = hashlib.sha256(json.dumps(reconstruction, separators=(",", ":")).encode()).hexdigest()
    r.need(calc == aux["aux_consumed_schedule_sha256"], "wrong auxiliary schedule digest")

    deploy = ready / "deploy/pretrained_model"
    dtype_sha = r.digest(deploy / "model.safetensors")
    witness = r.E / "round-03-acquisition/autonomous/train/T1/seed-4035/manifest.json"
    r.need(dtype_sha == r.digest(raw / "deploy/pretrained_model/model.safetensors")
           == parity_d["model_sha256"] == stock_d["model_sha256"] != r.BASE_SHA
           and r.norm_files(deploy) == reg["canonical_norm"] == r.norm_files(r.B0)
           and parity_d["raw_actor_run_sha256"] == r.digest(stock), "weight or canonical normalization drift")
    r.need(cpu_d["passed"] is True and cpu_d["device"] == "cpu" and cpu_d["frame"] == 0
           and cpu_d["raw_ready_max_action_difference"] <= 1e-6
           and cpu_d["raw_ready_preprocessed_state_equal"] is True
           and cpu_d["observation_manifest_sha256"] == r.digest(witness), "actual save/reload smoke mismatch")
    return {
        "kind": "round03-metered-actor-stage-audit-v1", "role": mode, "verified": True,
        "sources_current": reg["source_sha256"] == {str(p): r.digest(p) for p in r.static_paths()},
        "model_path": str(deploy), "model_sha256": dtype_sha, "actual_device_peak_mib": meter["device_peak_mib"],
        "optimizer_main_draws": frames["draws"], "auxiliary_draws": steps * 2, "latest_correction_draws": took,
        "selected_value_method": reg["value_method"],
        "cache_index_sha256": r.digest(cidx), "actor_contract_sha256": r.digest(r.REG),
        "meter_sha256": r.digest(meter_path), "stock_actor_sha256": r.digest(stock),
        "frame_overlay_sha256": r.digest(overlay), "norm_parity_sha256": r.digest(parity), "cpu_parity_sha256": r.digest(cpu),
        "behavioral_improvement_claim": False, "demonstrates_optimizer_not_behavior": True,
        "eligible_for_prospective_policy_evaluation": mode == "train",
    }


def smoke_ready():
    expected = material("smoke")
    r.need(expected["sources_current"] is True and r.load(r.SMOKE) == expected,
           "must independently seal the actual 16-step memory/optimizer/save-reload smoke first")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(r.ROLES))
    mode = parser.parse_args().mode
    out = r.HERE / f"actor-{mode}-audit.json"
    evidence = material(mode)
    r.need(evidence["sources_current"] is True, "actor source changed")
    if out.exists():
        r.need(r.load(out) == evidence, "changed previous actor receipt")
    else:
        r.save(out, evidence)
    print(f"VERIFIED_ROUND03_ACTOR_{mode.upper()} {r.digest(out)}")
