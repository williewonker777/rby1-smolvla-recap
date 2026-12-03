"""CPU tests only; no real registration, simulator, meter or GPU execution."""
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import repair as r


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        here = self.root / "repairs"
        acq = self.root / "acquisition"
        self.patch = patch.multiple(r, HERE=here, E=self.root, ACQUISITION=acq,
                                    REG=here / "replay-scope.json", COHORT=acq / "full-train-cohort.json",
                                    OUTPUT=here / "physical", INDEX=here / "repair-index.json")
        self.patch.start(); self.addCleanup(self.patch.stop)
        self.apatch = patch.multiple(r.acquisition, REG=acq / "registration.json", OUTPUT=acq / "autonomous")
        self.apatch.start(); self.addCleanup(self.apatch.stop)
        (r.E / "logs").mkdir()
        self.put(r.REG, {"fixture": True})
        self.put(r.acquisition.REG, {"fixture": True})

    @staticmethod
    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def cohort(self):
        doc = {"kind": "sealed-next-recap-train-cohort-v1", "rollouts_complete": True,
               "has_scripted_interventions": False, "eligible_for_policy_evaluation": False,
               "registration_sha256": r.sha(r.acquisition.REG),
               "calibration_cohort": {t: list(r.SEEDS) for t in r.TASKS},
               "episodes": [{"task": t, "seed": s, "split": "train", "original_success": False}
                            for t in r.TASKS for s in r.SEEDS]}
        self.put(r.COHORT, doc)
        return doc

    def test_cohort_must_be_complete_and_exact(self):
        with self.assertRaises(FileNotFoundError): r.cohort_rows()
        doc = self.cohort()
        self.assertEqual(len(r.cohort_rows()), 50)
        doc["episodes"].pop()
        self.put(r.COHORT, doc)
        with self.assertRaisesRegex(ValueError, "incomplete TRAIN"): r.cohort_rows()

    def test_eval_and_relabel_cannot_become_train(self):
        for key, value in (("eligible_for_policy_evaluation", True), ("has_scripted_interventions", True),
                           ("rollouts_complete", False)):
            doc = self.cohort(); doc[key] = value; self.put(r.COHORT, doc)
            with self.assertRaisesRegex(ValueError, "entire sealed"): r.cohort_rows()
        doc = self.cohort(); doc["episodes"][0]["original_success"] = 0; self.put(r.COHORT, doc)
        with self.assertRaisesRegex(ValueError, "wrong or incomplete"): r.cohort_rows()

    def test_no_repairs_for_successes(self):
        self.cohort(); rows = r.cohort_rows(); rows["T1", 4040]["original_success"] = True
        choices = r.decisions(rows)
        self.assertFalse(choices[0]["run_teacher"])
        self.assertEqual(sum(d["run_teacher"] for d in choices), 49)
        with self.assertRaisesRegex(ValueError, "actual failed"):
            r.parent_for({"behavior_policy": {"sha256": "p"}}, rows, "T1", 4040)

    def test_unregistered_seed_cannot_get_command(self):
        for task, seed in (("T0", 4040), ("T1", 4039), ("T1", 9500), ("T1", True)):
            with self.assertRaises(ValueError): r.command(task, seed)
        cmd = r.command("T9", 4044)
        self.assertIn("--parent", cmd)
        self.assertIn(str(r.acquisition.OUTPUT / "train/T9/seed-4044"), cmd)

    def test_dispositions_do_not_force_failed_teacher_positive(self):
        self.assertEqual(r.disposition(None, False), "excluded_no_takeover")
        self.assertEqual(r.disposition(100, False), "critic_only")
        self.assertEqual(r.disposition(100, True), "actor_and_critic")
        for cut, success in ((None, True), (0, False), (False, True), (100, 1)):
            with self.assertRaises(ValueError): r.disposition(cut, success)

    def test_missing_complete_acquisition_prevents_registration(self):
        r.REG.unlink()
        with patch.object(r.acquisition,"verify") as verify:
            with self.assertRaises(FileNotFoundError):
                r.register()
            verify.assert_not_called()
        self.assertFalse(r.REG.exists())

    def test_pure_physical_functions_are_exact_old_objects(self):
        self.assertIs(r.make_collector,r.prior.make_collector)
        self.assertIs(r.first_trigger,r.prior.first_trigger)
        self.assertIs(r.physical_record,r.prior.physical_record)
        self.assertIs(r.disposition,r.prior.disposition)
        self.assertIs(r.COLLECTORS,r.prior.COLLECTORS)
        self.assertIs(r.RECIPE,r.prior.RECIPE)

    def test_check_inputs_has_no_acquisition_or_rejection_access(self):
        with patch.object(r.sys,"argv",["repair.py","check-inputs"]), \
                patch.object(r,"source_hashes"),patch.object(r,"acquisition_evidence") as cohort, \
                patch.object(r.acquisition,"rejection_gate") as gate,patch.object(r.subprocess,"run") as run:
            r.main()
            cohort.assert_not_called();gate.assert_not_called();run.assert_not_called()

    def test_register_refuses_existing_before_any_inspection(self):
        with patch.object(r, "acquisition_evidence") as verify:
            with self.assertRaisesRegex(ValueError, "fresh repair"): r.register()
            verify.assert_not_called()

    def test_run_refuses_partial_without_launch(self):
        for partial in (r.record_path("intents", "T1", 4040),
                        r.OUTPUT / "train/T1/seed-4040.pending"):
            self.put(partial, {}) if partial.suffix == ".json" else partial.mkdir(parents=True)
            with patch.object(r, "read_rules", return_value=({}, {})), patch.object(r, "parent_for"), \
                 patch.object(r.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "never auto-retry"): r.run("T1", 4040)
                run.assert_not_called()
            partial.unlink() if partial.is_file() else partial.rmdir()

    def test_run_existing_audit_only_rechecks(self):
        self.put(r.record_path("audits", "T1", 4040), {})
        with patch.object(r, "read_rules", return_value=({}, {})), patch.object(r, "parent_for"), \
             patch.object(r, "audit", return_value={"audit": True}) as audit, patch.object(r.subprocess, "run") as run:
            self.assertEqual(r.run("T1", 4040), {"audit": True})
            audit.assert_called_once_with("T1", 4040); run.assert_not_called()

    def meter_fixture(self):
        task, seed = "T1", 4040
        command_path, meter_path = r.meter_paths(task, seed)
        cmd = r.command(task, seed)
        command_path.write_text(shlex_join(["sim", *cmd]) + "\n")
        start = 1700000000
        intent = {"task": task, "seed": seed, "command": cmd, "label": r.label(task, seed),
                  "registration_sha256": r.sha(r.REG), "created_unix_ns": start * 10**9}
        self.put(r.record_path("intents", task, seed), intent)
        begun = {"registration_sha256": r.sha(r.REG), "command_sha256": r.sha(command_path),
                 "intent_sha256": r.sha(r.record_path("intents", task, seed)),
                 "started_unix_ns": (start + 2) * 10**9}
        self.put(r.record_path("started", task, seed), begun)
        usage = {"command": cmd, "exit_code": 0, "error": None, "samples": 20, "device_peak_mib": 5000,
                 "started": datetime.fromtimestamp(start + 1, tz=timezone.utc).isoformat()}
        self.put(meter_path, usage)
        return {"registered_unix_ns": (start - 1) * 10**9}, command_path, meter_path, usage

    def test_meter_requires_matching_real_recorded_command(self):
        registration, cmd, meter, usage = self.meter_fixture()
        self.assertEqual(r.meter_evidence("T1", 4040, registration)[0]["meter_sha256"], r.sha(meter))
        usage["command"] = ["different"]
        self.put(meter, usage)
        with self.assertRaisesRegex(ValueError, "metered repair"):
            r.meter_evidence("T1", 4040, registration)

    def test_meter_rejects_error_and_memory_and_preexisting_usage(self):
        for key, value in (("samples", 0), ("error", "failed"), ("exit_code", 1), ("device_peak_mib", 15001)):
            registration, _, meter, usage = self.meter_fixture()
            usage[key] = value; self.put(meter, usage)
            with self.assertRaisesRegex(ValueError, "metered repair"):
                r.meter_evidence("T1", 4040, registration)
        with self.assertRaisesRegex(ValueError, "fresh registered"):
            r.require_live_meter("T1", 4040, registration)

    def test_direct_launch_command_file_not_sufficient(self):
        registration, _, meter, _ = self.meter_fixture(); meter.unlink()
        with self.assertRaisesRegex(ValueError, "live registered"):
            r.require_live_meter("T1", 4040, registration)

    def test_collect_cannot_create_started_record_outside_live_meter(self):
        registration, _, meter, _ = self.meter_fixture(); meter.unlink()
        started = r.record_path("started", "T1", 4040); started.unlink()
        parent = r.acquisition.OUTPUT / "train/T1/seed-4040"
        with patch.object(r, "read_rules", return_value=(registration, {})), \
             patch.object(r, "parent_for", return_value=(parent, {})), patch.object(r, "make_collector") as build:
            with self.assertRaisesRegex(ValueError, "live registered"):
                r.collect("T1", 4040, parent, r.OUTPUT)
            self.assertFalse(started.exists()); build.assert_not_called()

    def test_same_parent_contract_is_not_an_independent_seed_reservation(self):
        # Acquisition's sealed collision scan must remain usable after a repair
        # contract binds an already acquired family. This is not a new rollout.
        import re
        self.assertIsNone(re.search(r"(^|[-_])(registration|prereg|preregistration|plan|protocol|contract)([-_.]|$)",
                                   r.REG.name))

    def test_baseline_composition_keeps_tie_preference_and_no_match(self):
        hits = [{"rule": "closed"}, {"rule": "slip"}]
        plans = [Mock(return_value=iter([0])), Mock(return_value=iter([1]))]
        modules = [SimpleNamespace(failure_evidence=Mock(return_value=h), recovery_plan=p)
                   for h, p in zip(hits, plans)]
        root = self.root / "parent"
        with patch.object(r.baseline, "collected_plugin", return_value=modules):
            main = r.make_collector("T6", {"task": "T6"}, root)
        self.assertEqual(main.validate_parent(root), {"task": "T6"})
        with self.assertRaisesRegex(ValueError, "parent changed"): main.validate_parent(root / "other")
        self.assertEqual(main.failure_evidence([], [], "T6"), hits[1])
        self.assertEqual(list(main.recovery_plan(None, {})), [1])
        plans[0].assert_not_called()

    def test_finalize_requires_every_failed_parent_audited(self):
        registration = {"decisions": [{"task": "T1", "seed": 4040, "run_teacher": True}]}
        with patch.object(r, "read_rules", return_value=(registration, {})):
            with self.assertRaisesRegex(ValueError, "every failed"): r.finalize()


def shlex_join(args):
    import shlex
    return shlex.join(args)


class ExistingPhysicalEvidenceTests(unittest.TestCase):
    """Real previous TRAIN files are read, never copied or changed."""
    def test_existing_three_dispositions_and_numeric_video_integrity(self):
        cases = [("T3", 4030, "actor_and_critic"), ("T4", 4032, "critic_only"),
                 ("T7", 4032, "excluded_no_takeover")]
        for task, seed, expected in cases:
            with self.subTest(task=task):
                child = r.E / "next-round/repairs/train" / task / f"seed-{seed}"
                m = r.load(child / "manifest.json")
                parent = Path(m["parent"]); pm = r.load(parent / "manifest.json")
                row = r.physical_record(child, parent, pm, task, seed, pm["policy"])
                self.assertEqual(row["disposition"], expected)
                self.assertEqual(row["error"], 0.)
                self.assertTrue({"manifest.json", "execution.npz", "terminal_observation.npz"}.issubset(row["files_sha256"]))
                self.assertEqual(row["actor_positive_eligible"], expected == "actor_and_critic")
                self.assertEqual(row["critic_eligible"], expected != "excluded_no_takeover")

    def test_original_live_list_detector_and_readback_agree(self):
        child = r.E / "next-round/repairs/train/T6/seed-4032"
        m = r.load(child / "manifest.json"); cut = m["prefix_actions"]
        modules = r.baseline.collected_plugin("T6")
        with np.load(child / "execution.npz", allow_pickle=False) as x:
            self.assertEqual(r.first_trigger(modules, x, "T6", cut + 1), (cut, m["failure_proof"]))
            context = [json.loads(c) for c in x["fixture_context"][:cut + 1]]
            _, proof = r.baseline.choose(modules, list(x["diagnostics"][:cut + 1]), context, "T6")
            self.assertEqual(proof, m["failure_proof"])


if __name__ == "__main__":
    unittest.main()
