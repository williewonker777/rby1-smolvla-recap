"""CPU-only fixtures; never register production or invoke the stage runner."""
from datetime import datetime, timezone
import json
import numpy as np
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import acquire as a


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paths = {"LOCAL": self.root, "HERE": self.root / "evidence/run/acquisition",
                      "E": self.root / "evidence/run", "N": self.root / "evidence/run/prior",
                      "W": self.root / "workspace", "P": self.root / "workspace/project"}
        self.paths.update(OUTPUT=self.paths["HERE"] / "autonomous",
                          REG=self.paths["HERE"] / "registration.json",
                          MODEL=self.paths["N"] / "model",
                          V=self.paths["E"] / "evaluation",
                          TRAIN=self.paths["E"] / "training")
        for key, value in self.paths.items():
            if key != "REG":
                value.mkdir(parents=True, exist_ok=True)
        self.patcher = patch.multiple(a, **self.paths)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        (a.W / "datasets").mkdir()
        (a.E / "logs").mkdir()

    def put(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def custody_inputs(self):
        self.put(a.TRAIN / "corpus.json", {"episodes": [{"seed": 4039}]})
        for task in a.TASKS:
            self.put(a.P / "vla_lab/eval_seeds" / f"{task}.json",
                     {"task": task, "seeds": list(range(100000, 100050)), "note": "fixed"})

    def test_seed_scan_rejects_new_reservation(self):
        self.custody_inputs()
        self.assertEqual(len(a.seed_custody()), 11)
        self.put(a.E / "other-registration.json", {"seed_population": {"T1": [4040]}})
        with self.assertRaisesRegex(ValueError, "overlap"):
            a.seed_custody()

    def test_seed_scan_rejects_interrupted_physical_episode(self):
        self.custody_inputs()
        (a.W / "datasets/train/T10/seed-4044.pending").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "physical seed"):
            a.seed_custody()

    def test_own_registered_output_is_excluded_not_siblings(self):
        self.custody_inputs()
        self.put(a.REG, {"seeds": list(a.SEEDS)})
        (a.OUTPUT / "train/T1/seed-4040").mkdir(parents=True)
        self.assertEqual(len(a.seed_custody()), 11)

    def test_eval_fixture_drift_fails(self):
        self.custody_inputs()
        self.put(a.P / "vla_lab/eval_seeds/T2.json", {"task": "T2", "seeds": [4040]})
        with self.assertRaisesRegex(ValueError, "public seed"):
            a.seed_custody()

    def gate_fixture(self, phase="development"):
        report = {"criterion_passed" if phase == "development" else "passed": False}
        terminal = a.V / ("scientific-failure-" + phase + ".json")
        self.put(terminal, {"detail": report})
        self.put(a.V / (phase + "-report.json"), report)
        self.put(a.V / "plan.json", {"test": True})
        phases = ("development",) if phase == "development" else ("development", "confirmation")
        reg = {"phases": {ph: {"seeds": {t: list(range(4 if ph=="development" else 20)) for t in a.TASKS}}
                          for ph in phases}}
        for ph in phases:
            for arm in ("candidate", "R1", "B0"):
                for task in a.TASKS:
                    meter = a.V / "test-meters" / f"{ph}-{arm}-{task}.json"
                    self.put(meter, {"command": ["test-command", arm, task]})
                    self.put(a.V / ph / arm / task / "receipt.json",
                             {"command": ["test-command", arm, task], "meter": {"path": str(meter)},
                              "seeds": reg["phases"][ph]["seeds"][task]})
        ev = SimpleNamespace(
            audit_result=lambda: {"status": "scientific", "phase": phase, "path": str(terminal),
                                  "terminal_sha256": a.sha(terminal), "complete_evidence": False},
            plan=lambda: (reg, {"policies": {"candidate": {"path": str(a.MODEL),
                         "model_sha256": a.MODEL_SHA, "tree_sha256": a.TREE_SHA}}}))
        return ev

    def test_gate_checks_both_allowed_phases(self):
        for phase, count in (("development",120),("confirmation",720)):
            ev = self.gate_fixture(phase)
            with patch.object(a, "evaluator_module", return_value=ev), patch.object(a, "official_active", return_value=False):
                result = a.rejection_gate()
            self.assertEqual(result["audited_trials"],count)
            self.assertEqual(result["phase"],phase)

    def test_active_gate_never_imports_or_reads_evaluator(self):
        with patch.object(a, "official_active", return_value=True), patch.object(a, "evaluator_module") as mod:
            with self.assertRaisesRegex(ValueError, "still active"):
                a.rejection_gate()
            mod.assert_not_called()

    def test_operational_accepted_and_public_never_authorize(self):
        ev = self.gate_fixture()
        for status,phase in (("operational","development"),("completed_no_promotion","public"),("scientific","public")):
            ev.audit_result = lambda: {"status": status,"phase":phase,"complete_evidence":False}
            with patch.object(a, "evaluator_module", return_value=ev), patch.object(a,"official_active",return_value=False):
                with self.assertRaisesRegex(ValueError, "scientific rejection"):
                    a.rejection_gate()

    def test_restarted_evaluator_rejects_after_audit(self):
        ev = self.gate_fixture()
        with patch.object(a, "evaluator_module", return_value=ev), patch.object(a, "official_active", side_effect=[False,True]):
            with self.assertRaisesRegex(ValueError,"resumed"):
                a.rejection_gate()

    def test_mismatched_meter_seed_report_and_model_are_rejected(self):
        for kind in ("meter","seed","report","model"):
            ev = self.gate_fixture()
            if kind == "meter":
                self.put(a.V/"test-meters/development-B0-T10.json",{"command":["wrong"]})
            elif kind == "seed":
                path = a.V/"development/R1/T10/receipt.json"
                row = a.load(path);row["seeds"]=[1];self.put(path,row)
            elif kind == "report":
                self.put(a.V/"development-report.json",{"criterion_passed":True})
            else:
                reg,plan = ev.plan();plan["policies"]["candidate"]["model_sha256"]="wrong"
                ev.plan=lambda: (reg,plan)
            with patch.object(a,"evaluator_module",return_value=ev),patch.object(a,"official_active",return_value=False):
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    a.rejection_gate()

    def test_missing_terminal_does_not_register(self):
        with patch.object(a,"rejection_gate",side_effect=ValueError("missing proof")):
            with self.assertRaises(ValueError):
                a.register()
        self.assertFalse(a.REG.exists())

    def test_seed_contract_and_physical_sibling_collisions_rejected(self):
        self.custody_inputs()
        self.put(a.E/"new-contract.json",{"seed_population":{"T5":[4042]}})
        with self.assertRaisesRegex(ValueError,"overlap"):
            a.seed_custody()
        (a.E/"new-contract.json").unlink()
        (a.E/"other/train/T5/seed-4042").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,"physical seed"):
            a.seed_custody()

    def test_run_refuses_partial_without_launch(self):
        a.intent_path("T1").parent.mkdir(parents=True)
        self.put(a.intent_path("T1"), {"partial": True})
        with patch.object(a, "verify", return_value={}), patch.object(a.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "partial/prior"):
                a.run_task("T1")
            run.assert_not_called()

    def test_complete_receipt_is_reaudited_without_launch(self):
        self.put(a.HERE / "receipts/T1.json", {"complete": True})
        with patch.object(a, "verify", return_value={}), patch.object(a, "audit_task", return_value={}) as audit, \
                patch.object(a.subprocess, "run") as run:
            a.run_task("T1")
            audit.assert_called_once_with("T1")
            run.assert_not_called()

    def meter_fixture(self):
        self.put(a.REG, {"test_registration": True})
        self.put(a.intent_path("T1"), {"registration_sha256": a.sha(a.REG), "command": a.command("T1"),
                 "task": "T1", "label": a.label("T1"), "created_unix_ns": 1})
        prefix = a.E / "logs" / a.label("T1")
        meter = {"command": a.command("T1"), "exit_code": 0, "error": None, "samples": 5,
                 "device_peak_mib": 10000, "started": datetime.now(timezone.utc).isoformat()}
        mp = Path(str(prefix) + "-usage.json")
        self.put(mp, meter)
        expected = subprocess.check_output(["bash", "-c", 'printf "%q " "$@"', "_", "sim", *a.command("T1")], text=True)
        Path(str(prefix) + "-command.txt").write_text(expected + "\n")
        return mp, meter

    def test_meter_success_and_wrong_command_or_overbudget_rejected(self):
        mp, meter = self.meter_fixture()
        self.assertEqual(a.meter_evidence("T1", {"registered_unix_ns": 0})["sha256"], a.sha(mp))
        for bad in ({"device_peak_mib": 15001}, {"exit_code": 1}, {"samples": 0}, {"command": ["wrong"]}):
            self.put(mp, {**meter, **bad})
            with self.assertRaisesRegex(ValueError, "metered command"):
                a.meter_evidence("T1", {"registered_unix_ns": 0})

    def test_receipt_overwrite_is_rejected(self):
        path = a.HERE / "test-receipt.json"
        a.same_or_save(path, {"success": False})
        a.same_or_save(path, {"success": False})
        with self.assertRaisesRegex(ValueError, "receipt changed"):
            a.same_or_save(path, {"success": True})

    def test_training_clock_and_task_order_fixed(self):
        cmd = a.command("T1")
        self.assertEqual(cmd[cmd.index("--split") + 1], "train")
        self.assertEqual(cmd[cmd.index("--n-action-steps") + 1], "50")
        self.assertEqual(cmd[cmd.index("--seeds") + 1:cmd.index("--split")], list(map(str, range(4040, 4045))))
        with self.assertRaisesRegex(ValueError, "unregistered"):
            a.command("T11")

    def test_extra_partial_and_missing_rollouts_are_not_audited(self):
        with patch.dict(sys.modules, build_recap_mixed=SimpleNamespace(rollout_records=None)):
            with self.assertRaisesRegex(ValueError, "episode directory"):
                a.inspect_task("T1", {})
            for seed in a.SEEDS:
                (a.OUTPUT / "train/T1" / f"seed-{seed}").mkdir(parents=True)
            (a.OUTPUT / "train/T1/seed-4040.pending").mkdir()
            with self.assertRaisesRegex(ValueError, "episode directory"):
                a.inspect_task("T1", {})

    def test_physical_capture_checks_shapes_clock_control_and_videos(self):
        root = self.root / "physical"
        root.mkdir()
        reference = self.root / "original-control.json"
        keys = ("fps", "n_action_steps", "physics_dt", "camera_paths", "self_collision",
                "joint_names", "action_names", "camera_keys", "mapping", "camera_processing",
                "index_semantics", "outcome_semantics")
        m = {k: k for k in keys}
        self.put(reference, m)
        arrays = dict(states=np.zeros((3,16)),actions=np.zeros((3,16)),
                      simulator_targets=np.zeros((3,18)),camera_times=np.arange(9).reshape(3,3))
        np.savez(root/"execution.npz",**arrays)
        np.savez(root/"terminal_observation.npz",camera_times=np.ones(3))
        from unittest.mock import Mock
        video = Mock()
        mods = {"collect_recap_rollouts":SimpleNamespace(validate_saved_dataset=video),
                "rby1_format":SimpleNamespace(IMAGE_SHAPES={"front":(480,640)})}
        with patch.dict(sys.modules,mods),patch.object(a,"CONTROL_REFERENCE",reference):
            a.validate_physical_capture(root,m,3)
            self.assertEqual(video.call_count,1)
            for patch_array in ({"states":np.zeros((2,16))},
                                {"actions":np.full((3,16),np.nan)},
                                {"camera_times":np.arange(9)[::-1].reshape(3,3)}):
                np.savez(root/"execution.npz",**{**arrays,**patch_array})
                with self.subTest(array=list(patch_array)),self.assertRaises(ValueError):
                    a.validate_physical_capture(root,m,3)
            np.savez(root/"execution.npz",**arrays)
            with self.assertRaisesRegex(ValueError,"control contract"):
                a.validate_physical_capture(root,{**m,"physics_dt":"changed"},3)
            np.savez(root/"terminal_observation.npz",camera_times=np.ones(2))
            with self.assertRaisesRegex(ValueError,"terminal camera"):
                a.validate_physical_capture(root,m,3)

    def test_check_inputs_never_calls_gate_or_executes(self):
        with patch.object(sys,"argv",["acquire.py","check-inputs"]),patch.object(a,"seed_custody"), \
                patch.object(a,"source_hashes"),patch.object(a,"behavior_policy"), \
                patch.object(a,"rejection_gate") as gate,patch.object(a.subprocess,"run") as run:
            a.main()
            gate.assert_not_called()
            run.assert_not_called()
        self.assertFalse(a.REG.exists())

    def test_artifact_tree_detects_video_changes(self):
        episode = a.HERE / "fixture"
        episode.mkdir()
        (episode / "video.mp4").write_bytes(b"original")
        before = a.artifact_tree(episode)
        (episode / "video.mp4").write_bytes(b"changed")
        self.assertNotEqual(before, a.artifact_tree(episode))


if __name__ == "__main__":
    unittest.main()
