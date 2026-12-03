"""Reread genuine Round03 TRAIN parent files; no simulation or policy inference."""

import unittest
from unittest.mock import patch

import build_corpus as b


class BuildCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = b.read(b.ACQ / "registration.json")
        cls.first = b.read(b.ACQ / "receipts/T1.json")

    def test_all_five_real_r4_parents_reconstruct(self):
        self.assertEqual(self.first["registration_sha256"], b.digest(b.ACQ / "registration.json"))
        self.assertEqual([r["seed"] for r in self.first["episodes"]], list(b.TRAIN))
        for receipt in self.first["episodes"]:
            with self.subTest(seed=receipt["seed"]):
                row = b.latest_parent(receipt, self.reg)
                self.assertIs(row["success"], receipt["original_success"])
                self.assertTrue(row["calibration"])
                self.assertEqual(row["actor_start"], 0)
                self.assertEqual(row["numeric_sha256"], receipt["numeric_sha256"])
                self.assertTrue(row["video_sha256"])

    def test_changed_receipt_cannot_flip_a_real_outcome(self):
        receipt = self.first["episodes"][0]
        with self.assertRaisesRegex(ValueError, "actual parent outcome"):
            b.latest_parent(dict(receipt, original_success=not receipt["original_success"]), self.reg)

    def test_changed_recorded_camera_tree_is_refused(self):
        receipt = self.first["episodes"][0]
        with self.assertRaisesRegex(ValueError, "camera/data tree"):
            b.latest_parent(dict(receipt, artifact_tree_sha256="tampered"), self.reg)

    def test_nontraining_parent_is_refused_before_read(self):
        receipt = self.first["episodes"][0]
        with self.assertRaisesRegex(ValueError, "wrong latest parent"):
            b.latest_parent(dict(receipt, seed=9360), self.reg)

    def test_post_collection_binding_never_reuses_fresh_seed_search(self):
        # A real same-seed teacher descendant is not a second fresh parent.
        # Never create one during the currently running acquisition test.
        with patch.object(b.acquire, "verify", side_effect=AssertionError("fresh-only verifier called")), \
                patch.object(b.acquire, "seed_custody", side_effect=ValueError("valid child shares seed")):
            self.assertEqual(b.frozen_acquisition_registration(), self.reg)


if __name__ == "__main__":
    unittest.main()
