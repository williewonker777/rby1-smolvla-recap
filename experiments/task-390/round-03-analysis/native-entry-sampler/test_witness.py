import unittest

from witness import material, on_clock, reconsider, ROLE


class Fixed:
    def __init__(self, p):
        self.p = p

    def random(self):
        return self.p

    def choice(self, rows):
        return rows[0]


class Witness(unittest.TestCase):
    def setUp(self):
        self.old = {"source": ROLE, "task": "T3", "family": "T3:2", "success": True,
                    "correction_verified": True, "actor_start": 10, "preterminal_actions": 90}
        self.new = {**self.old, "family": "T3:3", "actor_start": 50}
        self.parent = {"source": "autonomous", "success": False, "family": "T3:3",
                       "n_action_steps": 50, "preterminal_actions": 95}
        self.es = {1: self.old, 2: self.new}

    def test_keeps_ordinary_or_other_task_unchanged(self):
        for source in ("autonomous", "oracle"):
            es = {**self.es, 1: {**self.old, "source": source}}
            self.assertEqual(reconsider((1, 13), es, {"T3": [(2, 50)]}, Fixed(0)), (1, 13))
        self.assertEqual(reconsider((1, 13), self.es, {"T2": [(2, 50)]}, Fixed(0)), (1, 13))

    def test_eligible_half_and_native_entry(self):
        self.assertTrue(on_clock(self.new, self.parent))
        self.assertEqual(reconsider((1, 13), self.es, {"T3": [(2, 50)]}, Fixed(.499)), (2, 50))
        self.assertEqual(reconsider((1, 13), self.es, {"T3": [(2, 50)]}, Fixed(.50)), (1, 13))
        self.assertFalse(on_clock(self.old, self.parent))
        self.assertFalse(on_clock(self.new, {**self.parent, "n_action_steps": 17}))

    def test_veto_wrong_task_cut_failure_or_terminal(self):
        for patch in ({"task": "T6"}, {"success": False}, {"correction_verified": False},
                      {"actor_start": 51}, {"preterminal_actions": 50}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                reconsider((1, 13), {**self.es, 2: {**self.new, **patch}}, {"T3": [(2, 50)]}, Fixed(0))
        with self.assertRaises(ValueError):
            reconsider((1, 90), self.es, {}, Fixed(0))
        with self.assertRaises(ValueError):
            reconsider((1, 13), {**self.es, 1: {**self.old, "success": False}}, {}, Fixed(0))

    def test_real_cpu_bound_multiset_has_no_optimizer_or_policy_claim(self):
        d = material()
        self.assertEqual(d["observed_stock_native_entry_draws"], 0)
        self.assertGreater(d["counterfactual_native_entry_draws"], 0)
        self.assertEqual(d["physical_historical_native_entries"][0]["take_over"], 100)
        self.assertEqual(sum(d["observed_source_task_slots"].values()), 24000)
        self.assertTrue(d["all_source_task_cells_equal"] and d["ordinary_frame_multiset_equal"])
        self.assertFalse(d["optimizer_run"] or d["production_eligible"] or d["behavior_or_generalization_claim"])


if __name__ == "__main__":
    unittest.main()
