"""Verify exact fail-closed mappings for both independently adjudicated value paths."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_actor as r


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        p = Path(work.name)
        self.primary, self.blend, self.corpus = p / "primary", p / "blend", p / "corpus.json"
        for root in (self.primary, self.blend):
            root.mkdir()
        self.data = {"episodes": [None] * 3}
        r.save(self.corpus, self.data)
        self.hash = r.digest(self.corpus)
        patcher = patch.multiple(r, PRIMARY_VALUE=self.primary, FIXED_EQUAL_VALUE=self.blend, CORPUS=self.corpus)
        patcher.start()
        self.addCleanup(patcher.stop)

    def primary_fail(self):
        checks = {k: k != "common_macro_mae" for k in r.VALUE_GATES}
        p = self.primary / "fit-receipt.json"
        r.save(p, dict(passed=False, manifest_sha256=self.hash, checks=checks))
        r.save(self.primary / "verification.json", dict(fit_receipt_sha256=r.digest(p), verified_episodes=3,
              eligible_for_round3_training=False, exact_gates=True, exact_reconstructed_labels=True,
              exact_projected_predictions=True))

    def successful(self, root, method, no_adaptive_weight=True):
        paths = dict(fit_receipt=root/"fit-receipt.json", report=root/"value-report.json",
                     labels=root/"value-labels.npz", verification=root/"verification.json")
        r.save(paths["fit_receipt"], dict(passed=True, checks=dict.fromkeys(r.VALUE_GATES, True), manifest_sha256=self.hash))
        paths["labels"].write_bytes(b"mock binding for selected label bytes")
        r.save(paths["report"], dict(viable=True, eligible_for_round3_training=True,
              manifest_sha256=self.hash, labels_sha256=r.digest(paths["labels"])))
        r.save(paths["verification"], dict(eligible_for_round3_training=True, verified_episodes=3,
              exact_gates=True, exact_reconstructed_labels=True, exact_projected_predictions=True,
              fit_receipt_sha256=r.digest(paths["fit_receipt"]), labels_sha256=r.digest(paths["labels"]),
              value_report_sha256=r.digest(paths["report"])))
        r.save(root/"selection.json", dict(kind="round03-verified-train-value-choice-v1", method=method,
              corpus_sha256=self.hash, no_policy_screen_used=True, no_fallback=True,
              no_adaptive_weight=no_adaptive_weight, primary_rejection_fit_receipt_sha256=r.digest(self.primary/"fit-receipt.json"),
              selected_files={k: {"path": str(v), "sha256": r.digest(v)} for k, v in paths.items()}))

    def test_sealed_primary_if_passing(self):
        self.successful(self.primary, "primary")
        self.assertEqual(r.value_choice(self.data)["method"], "primary")

    def test_fixed_blend_only_after_verified_rejection(self):
        self.primary_fail()
        self.successful(self.blend, "fixed_equal_prior_ensemble_and_fresh")
        choice = r.value_choice(self.data)
        self.assertEqual(choice["method"], "fixed_equal_prior_ensemble_and_fresh")
        self.assertEqual(choice["value_files"]["labels"]["path"], str(self.blend/"value-labels.npz"))

    def test_missing_blend_stops_rejected_primary(self):
        self.primary_fail()
        with self.assertRaises(FileNotFoundError):
            r.value_choice(self.data)

    def test_adaptively_weighted_blend_is_rejected(self):
        self.primary_fail()
        self.successful(self.blend, "fixed_equal_prior_ensemble_and_fresh", no_adaptive_weight=False)
        with self.assertRaisesRegex(ValueError, "unverified critic"):
            r.value_choice(self.data)

    def test_tampered_label_cannot_reach_actor(self):
        self.primary_fail()
        self.successful(self.blend, "fixed_equal_prior_ensemble_and_fresh")
        (self.blend/"value-labels.npz").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "unverified critic"):
            r.value_choice(self.data)

    def test_two_competing_eligible_methods_refused(self):
        self.successful(self.primary, "primary")
        self.successful(self.blend, "fixed_equal_prior_ensemble_and_fresh")
        with self.assertRaisesRegex(ValueError, "contradictory"):
            r.value_choice(self.data)


if __name__ == "__main__":
    unittest.main()
