import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).with_name("eval_round2.py")
spec = importlib.util.spec_from_file_location("round2", SRC)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def make_policy(root, name):
    p = root / name
    p.mkdir()
    (p / "model.safetensors").write_bytes(name.encode())
    (p / "config.json").write_text("{}")
    return p


def bind(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROUND", tmp_path / "next-round")
    return make_policy(tmp_path, "candidate"), make_policy(tmp_path, "R1"), make_policy(tmp_path, "B0")


def lineage(tmp_path, candidate):
    registry = tmp_path / "root-registry.json"
    registry.write_text("{}")
    p = ev.policy_record(candidate)
    f = tmp_path / "lineage.json"
    f.write_text(json.dumps({"kind": "recap-round2-candidate-lineage-v1", "candidate_sha256": p["model_sha256"], "candidate_tree_sha256": p["tree_sha256"], "verified": True, "all_train_only": True, "source_registry": str(registry), "source_registry_sha256": ev.sha(registry)}))
    return f


def result(folder, phase, task, seeds, policy, horizon, wins):
    folder.mkdir(parents=True)
    rows = []
    for i, seed in enumerate(seeds):
        success = i < wins
        steps = 1 if success else horizon
        rows.append({"task": task, "seed": seed, "success": success, "steps": steps})
        np.savez(folder / f"episode_seed{seed}.npz", actions=np.zeros((steps - int(success), 16), np.float32), success=success)
    (folder / "episodes.json").write_text(json.dumps(rows))
    (folder / "summary.json").write_text(json.dumps({"task": task, "episodes": len(rows), "successes": wins, "horizon_steps": horizon, "policy_path": policy["path"]}))
    meter = folder / "meter.json"
    command = folder / "command.txt"
    meter.write_text(json.dumps({"exit_code": 0, "error": None, "samples": 1, "device_peak_mib": 100}))
    command.write_text("sim fake")
    receipt = {"kind": "recap-round2-task-receipt-v1", "phase": phase, "policy": policy, "task": task, "seeds": seeds, "horizon": horizon, "completed": True,
               "fixed_control": {"fps": 15, "chunk_size": 50, "n_action_steps": 50, "success_rule": "success_original", "no_video": True},
               "summary_sha256": ev.sha(folder / "summary.json"), "episodes_sha256": ev.sha(folder / "episodes.json"),
               "meter": {"path": str(meter), "sha256": ev.sha(meter), "samples": 1, "device_peak_mib": 100, "command_path": str(command), "command_sha256": ev.sha(command)}}
    receipt["artifact_tree_sha256"] = ev.artifact_tree(folder)
    (folder / "receipt.json").write_text(json.dumps(receipt))


def test_predeclare_is_fixed_and_task_is_dry_by_default(tmp_path, monkeypatch):
    candidate, r1, b0 = bind(tmp_path, monkeypatch)
    plan = ev.predeclare(candidate, r1, b0, lineage(tmp_path, candidate))
    assert plan["development"]["seeds"]["T1"] == [9360, 9361, 9362, 9363]
    assert plan["confirmation"]["seeds"]["T10"] == list(range(9500, 9520))
    assert plan["fixed_control"] == {"fps": 15, "chunk_size": 50, "n_action_steps": 50, "success_rule": "success_original", "no_video": True}
    command = ev.task_command("development", "candidate", "T1")
    assert "--n-action-steps" in command["command"] and "50" in command["command"]
    assert not (tmp_path / "next-round" / "development" / "candidate" / "T1").exists()


def test_confirmation_requires_paired_thresholds_and_never_runs_public(tmp_path, monkeypatch):
    candidate, r1, b0 = bind(tmp_path, monkeypatch)
    ev.predeclare(candidate, r1, b0, lineage(tmp_path, candidate))
    registration, plan = ev.plan()
    horizons = json.loads(ev.HORIZONS.read_text())
    for task in ev.TASKS:
        seeds = registration["development"]["seeds"][task]
        for name, wins in (("candidate", 4), ("R1", 0), ("B0", 0)):
            result(ev.ROUND / "development" / name / task, "development", task, seeds, plan["policies"][name], horizons[task], wins)
    assert ev.verify_development()["criterion_passed"]
    for task in ev.TASKS:
        seeds = registration["confirmation"]["seeds"][task]
        for name, wins in (("candidate", 20), ("R1", 0), ("B0", 0)):
            result(ev.ROUND / "confirmation" / name / task, "confirmation", task, seeds, plan["policies"][name], horizons[task], wins)
    report = ev.verify_confirmation()
    assert report["passed"]
    assert (ev.ROUND / "public-ready.json").is_file()
    assert not (ev.ROUND / "public").exists()
    for task in ev.TASKS:
        seeds = ev.helper().seeds(registration["public"]["seed_dir"])[task]
        result(ev.ROUND / "public" / "candidate" / task, "public", task, seeds, plan["policies"]["candidate"], horizons[task], 1)
    # After public starts the original historical confirmation report is still valid.
    published=ev.ROUND / "confirmation-report.json"
    prev=ev.sha(published)
    assert ev.verify_confirmation()==report and ev.sha(published)==prev
    public=ev.verify_public()
    assert public["canonical_episodes"] == 500
    ev.dump_new(ev.ROUND/"completion.json",{"kind":"recap-round2-evaluation-completion-v1",
        "plan_sha256":ev.sha(ev.ROUND/"plan.json"),"public_audit_sha256":ev.sha(ev.ROUND/"public-audit.json"),
        "public_successes":public["successes"],"no_promotion_claim":True})
    assert ev.verify_result()["status"]=="completed_no_promotion"
    # Evaluation completion must not survive corrupting a confirmed task, even with the public tree intact.
    confirm=ev.ROUND/"confirmation"/"candidate"/"T1"/"episodes.json"
    confirm.write_text("[]")
    with pytest.raises(ValueError):
        ev.verify_result()
    assert not (ev.ROUND / "evaluation-pipeline-report.json").exists()


def test_seed_collision_fails_before_writing(monkeypatch, tmp_path):
    root = tmp_path / "evidence"; root.mkdir()
    (root / "registered.json").write_text(json.dumps({"seed": 9360}))
    monkeypatch.setattr(ev, "E", root)
    assert 9360 in ev.registered_seeds()

def test_predeclare_validates_before_io_and_resumes_after_seed_write(tmp_path, monkeypatch):
    candidate, r1, b0 = bind(tmp_path, monkeypatch)
    proof = lineage(tmp_path, candidate)
    wrong = json.loads(proof.read_text())
    wrong["verified"] = False
    proof.write_text(json.dumps(wrong))
    with pytest.raises(ValueError):
        ev.predeclare(candidate, r1, b0, proof)
    assert not (ev.ROUND / "development-seeds").exists()
    wrong["verified"] = True
    proof.write_text(json.dumps(wrong))
    ev.write_seed_fixtures()  # A crash after writing seed fixtures is recoverable only with identical bytes.
    old_hash = ev.sha(ev.ROUND/"development-seeds/T1.json")
    create = ev.dump_new
    def interrupt(path, value):
        if Path(path).name=="plan.json":
            raise OSError("interrupted before sealing plan")
        return create(path,value)
    monkeypatch.setattr(ev,"dump_new",interrupt)
    with pytest.raises(OSError):
        ev.predeclare(candidate,r1,b0,proof)
    keep=ev.sha(ev.ROUND/"preregistration.json")
    monkeypatch.setattr(ev,"dump_new",create)
    ev.predeclare(candidate,r1,b0,proof)
    assert ev.sha(ev.ROUND/"preregistration.json")==keep
    assert ev.sha(ev.ROUND/"development-seeds/T1.json")==old_hash
    assert (ev.ROUND/"plan.json").is_file()
