"""CPU-only fixtures; never register production or invoke the stage runner."""
from datetime import datetime, timezone
import json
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
                          MODEL=self.paths["N"] / "model")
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
        self.put(a.N / "corpus.json", {"episodes": [{"seed": 4034}]})
        for task in a.TASKS:
            self.put(a.P / "vla_lab/eval_seeds" / f"{task}.json",
                     {"task": task, "seeds": list(range(100000, 100050)), "note": "fixed"})

    def test_seed_scan_rejects_new_reservation(self):
        self.custody_inputs()
        self.assertEqual(len(a.seed_custody()), 11)
        self.put(a.E / "other-registration.json", {"seed_population": {"T1": [4035]}})
        with self.assertRaisesRegex(ValueError, "overlap"):
            a.seed_custody()

    def test_seed_scan_rejects_interrupted_physical_episode(self):
        self.custody_inputs()
        (a.W / "datasets/train/T10/seed-4039.pending").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "physical seed"):
            a.seed_custody()

    def test_own_registered_output_is_excluded_not_siblings(self):
        self.custody_inputs()
        self.put(a.REG, {"seeds": list(a.SEEDS)})
        (a.OUTPUT / "train/T1/seed-4035").mkdir(parents=True)
        self.assertEqual(len(a.seed_custody()), 11)

    def test_eval_fixture_drift_fails(self):
        self.custody_inputs()
        self.put(a.P / "vla_lab/eval_seeds/T2.json", {"task": "T2", "seeds": [4035]})
        with self.assertRaisesRegex(ValueError, "public seed"):
            a.seed_custody()

    def gate_fixture(self):
        totals = {"candidate": 17, "R1": 18, "B0": 24}
        report = {"totals": totals, "criterion_passed": False, "selection_only": True}
        terminal = a.N / "scientific-failure-development.json"
        self.put(terminal, {"detail": report})
        self.put(a.N / "development-report.json", report)
        self.put(a.N / "plan.json", {"test": True})
        for arm in totals:
            for task in a.TASKS:
                meter = a.N / "test-meters" / f"{arm}-{task}.json"
                self.put(meter, {"command": ["test-command", arm, task]})
                self.put(a.N / "development" / arm / task / "receipt.json",
                         {"command": ["test-command", arm, task], "meter": {"path": str(meter)}})
        ev = SimpleNamespace(
            verify_result=lambda: {"status": "scientific", "phase": "development", "path": str(terminal)},
            plan=lambda: ({}, {"policies": {"candidate": {"path": str(a.MODEL),
                         "model_sha256": a.MODEL_SHA, "tree_sha256": a.TREE_SHA}}}),
            scores=lambda phase, arm, r, p: (None, totals[arm]))
        return ev, totals

    def test_gate_independently_checks_all_arms(self):
        ev, _ = self.gate_fixture()
        with patch.dict(sys.modules, eval_round2=ev), patch.object(a, "official_active", return_value=False):
            result = a.rejection_gate()
        self.assertEqual(result["audited_trials"], 120)
        self.assertEqual(len(result["receipts_sha256"]), 30)

    def test_gate_rejects_timeout_and_active_process(self):
        ev, _ = self.gate_fixture()
        ev.verify_result = lambda: {"status": "operational", "phase": "development"}
        with patch.dict(sys.modules, eval_round2=ev), patch.object(a, "official_active", return_value=False):
            with self.assertRaisesRegex(ValueError, "completed R4"):
                a.rejection_gate()
        with patch.dict(sys.modules, eval_round2=ev), patch.object(a, "official_active", return_value=True):
            with self.assertRaisesRegex(ValueError, "still active"):
                a.rejection_gate()

    def test_gate_rejects_comparator_or_report_drift(self):
        ev, totals = self.gate_fixture()
        totals["B0"] = 1  # Actual audited comparator differs from saved report.
        with patch.dict(sys.modules, eval_round2=ev), patch.object(a, "official_active", return_value=False):
            with self.assertRaisesRegex(ValueError, "independently audited"):
                a.rejection_gate()

    def test_gate_rejects_different_meter_command(self):
        ev, _ = self.gate_fixture()
        self.put(a.N / "test-meters/R1-T10.json", {"command": ["wrong"]})
        with patch.dict(sys.modules, eval_round2=ev), patch.object(a, "official_active", return_value=False):
            with self.assertRaisesRegex(ValueError, "meter command drift"):
                a.rejection_gate()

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
        self.assertEqual(cmd[cmd.index("--seeds") + 1:cmd.index("--split")], list(map(str, range(4035, 4040))))
        with self.assertRaisesRegex(ValueError, "unregistered"):
            a.command("T11")

    def test_extra_partial_and_missing_rollouts_are_not_audited(self):
        with patch.dict(sys.modules, build_recap_mixed=SimpleNamespace(rollout_records=None)):
            with self.assertRaisesRegex(ValueError, "episode directory"):
                a.inspect_task("T1", {})
            for seed in a.SEEDS:
                (a.OUTPUT / "train/T1" / f"seed-{seed}").mkdir(parents=True)
            (a.OUTPUT / "train/T1/seed-4035.pending").mkdir()
            with self.assertRaisesRegex(ValueError, "episode directory"):
                a.inspect_task("T1", {})

    def test_artifact_tree_detects_video_changes(self):
        episode = a.HERE / "fixture"
        episode.mkdir()
        (episode / "video.mp4").write_bytes(b"original")
        before = a.artifact_tree(episode)
        (episode / "video.mp4").write_bytes(b"changed")
        self.assertNotEqual(before, a.artifact_tree(episode))


if __name__ == "__main__":
    unittest.main()
