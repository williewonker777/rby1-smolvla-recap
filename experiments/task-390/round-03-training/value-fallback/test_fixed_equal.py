"""CPU-only checks; no whole-population blend, method declaration, or output writes."""

from copy import deepcopy
import re
import unittest
from unittest.mock import patch, Mock

import numpy as np
import fixed_equal as f
from projected import project, CHECKS, may_publish
from value_common import load, N, sha, binding


class FixedEqualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus, cls.prior, cls.old_root, cls.old_report, cls.raw_report, cls.failed = f.check(False)
        cls.proof = load(f.PRIMARY / "verification.json")

    def test_real_primary_failure_exactly_one_gate(self):
        self.assertEqual(len(self.corpus["episodes"]), 947)
        self.assertEqual([k for k, v in self.failed["checks"].items() if not v], ["common_macro_mae"])
        self.assertFalse(self.failed["passed"])
        self.assertAlmostEqual(self.failed["common874_macro_mae"]["prior"], .07517114784218011)

    def test_positive_primary_cannot_open_fallback(self):
        passing = deepcopy(self.failed)
        passing["checks"] = {k: True for k in CHECKS}
        passing["passed"] = True
        with self.assertRaisesRegex(ValueError, "scientific primary failure"):
            f.validate_failure(passing, self.proof, 947)

    def test_incomplete_primary_rejected(self):
        failed = deepcopy(self.failed)
        del failed["checks"]["full_cohort"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            f.validate_failure(failed, self.proof, 947)

    def test_operational_or_partial_proof_rejected(self):
        for key, value in (("exact_gates", False), ("max_checkpoint_prediction_error", .001),
                           ("verified_episodes", 946), ("family_nonmembership_checks", 946),
                           ("eligible_for_round3_training", True)):
            proof = dict(self.proof, **{key: value})
            with self.assertRaisesRegex(ValueError, "scientific primary failure"):
                f.validate_failure(self.failed, proof, 947)

    def test_fixed_weights_and_component_projection_order(self):
        e = dict(preterminal_actions=100, horizon=100, success=False)
        prior = np.full(101, -.25)
        raw_fresh = np.full(101, -.9)
        value, count = f.fixed_blend(prior, raw_fresh, e)
        self.assertGreater(count, 0)
        self.assertEqual(value[-1], -.375)
        incorrectly_projected_average = np.clip(.5 * prior + .5 * raw_fresh,
                                                -1 + np.arange(101)/200, 0)
        self.assertNotEqual(value[-1], incorrectly_projected_average[-1])

    def test_prior_invalid_support_must_not_be_repaired_silently(self):
        e = dict(preterminal_actions=100, horizon=100, success=False)
        with self.assertRaisesRegex(ValueError, "prior violates"):
            f.fixed_blend(np.full(101, -.99), np.zeros(101), e)

    def test_nonfinite_and_shape_mismatch_rejected(self):
        e = dict(preterminal_actions=100, horizon=100, success=False)
        for a in (np.full(100, -.2), np.full(101, np.nan)):
            with self.assertRaisesRegex(ValueError, "incomplete selected"):
                f.fixed_blend(a, np.zeros(101), e)

    def test_older_inference_refuses_shared_or_test_scope(self):
        for row in (self.corpus["episodes"][0],
                    dict(self.corpus["episodes"][874], seed=9360)):
            with self.assertRaisesRegex(ValueError, "genuinely new"):
                f.infer_older_new(row, {})

    def test_actual_new_frame_cache_binding(self):
        e = self.corpus["episodes"][874]
        x = f.physical_feature(e)
        self.assertEqual(x.shape, (e["preterminal_actions"] + 1, 592))
        self.assertTrue(np.isfinite(x).all())
        altered = dict(e, success=not e["success"])
        with self.assertRaisesRegex(ValueError, "binding"):
            f.physical_feature(altered)

    def test_real_new_family_older_component_cpu_witness(self):
        # One real new observation sequence only. No combination with the fresh
        # model or whole-population outcomes is evaluated before declaration.
        e = self.corpus["episodes"][874]
        models = f.load_older_models(self.old_report, [e])
        value, clipping = f.infer_older_new(e, models)
        self.assertEqual(value.shape, (e["preterminal_actions"] + 1,))
        lower = -1 + np.arange(len(value))/(2 * e["horizon"])
        self.assertTrue(np.all((value >= lower) & (value <= 0)))
        self.assertEqual(len(clipping), 2)
        for root in f.MEMBERS:
            self.assertNotIn(e["family"], models[root, f.fold_for(e["family"])][3])

    def test_primary_prediction_rows_and_hash_are_bound(self):
        raw = f.read_primary(self.corpus["episodes"])
        self.assertEqual(len(raw), 947)
        for e in self.corpus["episodes"]:
            self.assertEqual(raw[e["episode_index"]].shape, (e["preterminal_actions"] + 1,))
        hashes = f.binding_hashes()
        self.assertEqual(hashes[str(f.PRIMARY/"fit-receipt.json")],
                         self.proof["fit_receipt_sha256"])

    def test_contract_does_not_reserve_physical_seed_again(self):
        self.assertEqual(f.CONTRACT, "value-contract.json")
        self.assertIsNone(re.search(
            r"(^|[-_])(registration|prereg|preregistration|plan|protocol)([-_.]|$)", f.CONTRACT))

    def test_any_gate_failure_still_prevents_publication(self):
        for key in CHECKS:
            doc = dict(passed=False, checks={k: k != key for k in CHECKS})
            self.assertFalse(may_publish(doc))

    def test_no_method_output_created_by_tests(self):
        self.assertFalse(f.OUTPUT.exists())


if __name__ == "__main__":
    unittest.main()
