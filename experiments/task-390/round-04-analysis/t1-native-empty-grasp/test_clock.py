import unittest
import numpy as np

from native_clock import remaining_windows,material


class Timing(unittest.TestCase):
    def test_prior_grip_action_alignment(self):
        a=np.zeros(110)
        p=np.zeros((110,3));p[100,2]=.041
        a[49]=.501
        available=remaining_windows(100,a,p)
        self.assertEqual(max(x["span"] for x in available),49)
        self.assertTrue(all(x["sufficient_for_tcp_only"] for x in available))
        a[100]=1.
        self.assertEqual(available,remaining_windows(100,a,p))
        a[99]=1.
        self.assertEqual(remaining_windows(100,a,p),[])

    def test_not_genuine_query_or_exact_enough_retreat(self):
        a=np.zeros(109)
        p=np.zeros((109,3));p[100,2]=.04
        self.assertFalse(any(x["sufficient_for_tcp_only"] for x in remaining_windows(100,a,p)))
        with self.assertRaises(ValueError):
            remaining_windows(99,a,p)

    def test_actual_two_previous_live_tcp_matches_and_only_native_t100(self):
        d=material()
        self.assertEqual(d["t100_remaining_controls"],442)
        self.assertEqual([x["suitable_robot_only_window_count"] for x in d["native_observations"]],[0,40,0,0])
        self.assertTrue(d["object_and_distance_conditions_unavailable_offline"])
        self.assertFalse(d["authorization"] or d["performed_new_replay"])


if __name__=="__main__":
    unittest.main()
