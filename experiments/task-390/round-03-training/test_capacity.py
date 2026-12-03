"""Actual sealed prior corpus plus synthetic capacity extremities, not simulated data."""

from copy import deepcopy
import unittest

from capacity import TASKS, TRAIN, bound_contract, verify_append


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc, prior = bound_contract()
        cls.prior = prior["episodes"]
        cls.cap = cls.doc["capacity"]

    def synthetic_arithmetic_snapshot(self, with_children=True):
        rows = [dict(row, calibration=False) for row in self.prior]
        for task in TASKS:
            for seed in TRAIN:
                common = dict(task=task, seed=seed, family=f"{task}:{seed}", preterminal_actions=500)
                rows.append(dict(common, episode_index=len(rows), source="autonomous",
                                 calibration=True, success=False, actor_start=0, numeric_sha256="parent"))
                if with_children:
                    success = seed % 2 == 0
                    rows.append(dict(common, episode_index=len(rows), source="scripted_recovery",
                                     calibration=False, success=success, actor_start=50,
                                     correction_verified=success, numeric_sha256="changed-child"))
        return rows

    def test_true_frozen_prior_and_worst_case_cap(self):
        self.assertEqual(len(self.prior), 874)
        self.assertEqual(self.cap["old_per_task_counts"]["T3"], 100)
        out = verify_append(self.prior, self.synthetic_arithmetic_snapshot(), self.cap)
        self.assertEqual(out["total"], 974)
        self.assertEqual(out["counts_per_task"]["T3"], 110)
        self.assertEqual(out["latest_actor_positive_branches"], 20)
        self.assertEqual(out["latest_critic_only_branches"], 30)

    def test_parent_only_is_not_fake_correction(self):
        out = verify_append(self.prior, self.synthetic_arithmetic_snapshot(False), self.cap)
        self.assertEqual(out["total"], 924)
        self.assertEqual(out["latest_actor_positive_branches"], 0)

    def test_old_success_rows_cannot_be_mutated_or_discarded(self):
        rows = self.synthetic_arithmetic_snapshot()
        rows[0] = dict(rows[0], success=not rows[0]["success"])
        with self.assertRaisesRegex(ValueError, "changed prior"):
            verify_append(self.prior, rows, self.cap)

    def test_old_calibration_not_carried_forward(self):
        rows = self.synthetic_arithmetic_snapshot()
        i = next(i for i, r in enumerate(self.prior) if r["calibration"] is True)
        rows[i]["calibration"] = True
        with self.assertRaisesRegex(ValueError, "changed prior"):
            verify_append(self.prior, rows, self.cap)

    def test_no_correction_of_ordinary_success(self):
        rows = self.synthetic_arithmetic_snapshot()
        rows[len(self.prior)]["success"] = True
        with self.assertRaisesRegex(ValueError, "real failed parent"):
            verify_append(self.prior, rows, self.cap)

    def test_failed_teacher_must_never_be_actor_positive(self):
        rows = self.synthetic_arithmetic_snapshot()
        x = next(r for r in rows[len(self.prior):] if r["source"] == "scripted_recovery" and not r["success"])
        x["correction_verified"] = True
        with self.assertRaisesRegex(ValueError, "unverified"):
            verify_append(self.prior, rows, self.cap)

    def test_registered_population_cannot_be_replaced_by_other_seed(self):
        rows = self.synthetic_arithmetic_snapshot(False)
        x = rows[-1]
        x["seed"] = 9360
        x["family"] = "T10:9360"
        with self.assertRaisesRegex(ValueError, "registered latest"):
            verify_append(self.prior, rows, self.cap)

    def test_child_must_be_physically_changed_and_unique(self):
        rows = self.synthetic_arithmetic_snapshot()
        start = len(self.prior)
        rows[start+1]["numeric_sha256"] = rows[start]["numeric_sha256"]
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            verify_append(self.prior, rows, self.cap)
        rows = self.synthetic_arithmetic_snapshot()[:-1]
        duplicate = deepcopy(rows[start+1])
        duplicate["episode_index"] = len(rows)
        rows.append(duplicate)
        other = dict(self.cap, max_per_task_by_registered_new_rows={t: 110 for t in TASKS})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify_append(self.prior, rows, other)


if __name__ == "__main__":
    unittest.main()
