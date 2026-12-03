"""CPU tests distinguishing true takeover from teacher-altered decision states."""

from collections import Counter
import unittest

from audit import timing, unpack


def episode(cut=87):
    return dict(actor_start=cut, preterminal_actions=200, source="scripted_recovery",
                family="T8:4039", correction_verified=True, success=True)


class ClockCustodyTests(unittest.TestCase):
    def test_off_clock_fork_is_not_next_clock_row(self):
        out = timing(87, 125, Counter({87: 1, 91: 2, 100: 3}))
        self.assertEqual(out["preceding_or_equal_native_query"], 50)
        self.assertEqual(out["controls_to_first_native_grid_at_or_after_takeover"], 13)
        self.assertFalse(out["true_initial_query_is_teacher_entry"])
        self.assertEqual(out["exact_entry_draws"], 1)
        self.assertEqual(out["first_ten_entry_region_draws"], 3)
        self.assertEqual(out["on_clock_continuation_draws"], 3)

    def test_exact_grid_entry_is_not_continuation(self):
        out = timing(100, 165, Counter({100: 3, 150: 2}))
        self.assertEqual(out["preceding_or_equal_native_query"], 100)
        self.assertEqual(out["controls_to_first_native_grid_at_or_after_takeover"], 0)
        self.assertTrue(out["true_initial_query_is_teacher_entry"])
        self.assertEqual(out["exact_entry_draws"], 3)
        self.assertEqual(out["on_clock_continuation_draws"], 2)

    def test_later_grid_draw_does_not_supply_entry_coverage(self):
        out = timing(87, 123, Counter({100: 2}))
        self.assertEqual(out["exact_entry_draws"], 0)
        self.assertEqual(out["first_ten_entry_region_draws"], 0)
        self.assertEqual(out["earliest_teacher_start_offset"], 13)

    def test_count_reconciliation_separates_entry_and_continuation(self):
        counts = {"clock_frame_v1:4:87": 1, "clock_frame_v1:4:100": 2, "episode:4": 3,
                  "family:T8:4039": 3, "verified_episode:4": 3, "scripted_recovery": 3}
        _, roles, _ = unpack(counts, {4: episode()})
        self.assertEqual(roles, {"teacher_entry_off_clock": 1, "teacher_continuation_on_clock": 2})
        counts["episode:4"] = 2
        with self.assertRaisesRegex(ValueError, "episode counter"):
            unpack(counts, {4: episode()})

    def test_do_not_count_pre_takeover_or_failed_teacher(self):
        with self.assertRaisesRegex(ValueError, "actor window"):
            unpack({"clock_frame_v1:4:86": 1}, {4: episode()})
        with self.assertRaisesRegex(ValueError, "failed teacher"):
            unpack({"clock_frame_v1:4:88": 1}, {4: dict(episode(), success=False)})


if __name__ == "__main__":
    unittest.main()
