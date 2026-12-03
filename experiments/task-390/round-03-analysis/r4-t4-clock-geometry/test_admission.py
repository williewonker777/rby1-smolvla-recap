"""Validates the actually captured prefix; all mock finger inputs are fictitious."""

import unittest

from admission_only import CLOCK, JOINTS, decision, exact_evidence


class StaticAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = exact_evidence()

    def assess(self, **overrides):
        q, u, target, h, ctx, _ = self.e
        kwargs = dict(t=CLOCK, states16=q, applied_actions16=u, simulator_targets=target,
                      observations=h, drawer_context=ctx, measured_joint_positions=dict(zip(JOINTS, [-.043, .045])))
        kwargs.update(overrides)
        return decision(self.e, **kwargs)

    def test_true_exact_pre_action_with_mock_valid_fingers_never_authorizes_motors(self):
        out, why = self.assess()
        self.assertEqual(why, None)
        self.assertEqual(out["original_query"], 200)
        self.assertTrue(out["no_physics_or_motor_operation_here"])
        self.assertFalse(out["physical_intervention_authorized"])

    def test_wrong_chronology_is_not_native_entry(self):
        self.assertEqual(self.assess(t=201), (None, "not_exact_native_50_query"))

    def test_wrong_applied_target_rejected_even_with_valid_sensor(self):
        d = self.e[2].copy()
        d[-1, 0] += .0001
        self.assertEqual(self.assess(simulator_targets=d), (None, "different_original_states_or_applied_controls"))

    def test_perturbed_drawer_progress_rejected(self):
        d = [dict(c) for c in self.e[4]]
        d[-1]["progress"] += .001
        self.assertEqual(self.assess(drawer_context=d), (None, "different_measured_drawer_history"))

    def test_grip_command_not_observable_finger_joint_pose(self):
        self.assertEqual(self.assess(measured_joint_positions={"grip_open": 1}), (None, "missing_live_finger_positions"))
        self.assertEqual(self.assess(measured_joint_positions=None), (None, "missing_live_finger_positions"))

    def test_signed_joints_and_interval_enforced(self):
        for l, r in ((-.046, .04), (-.04, .05), (.043, .043), (-.039, .045), (float("nan"), .043)):
            with self.subTest(left=l,right=r):
                self.assertEqual(self.assess(measured_joint_positions=dict(zip(JOINTS, [l,r]))),
                                 (None, "outside_static_aperture_envelope"))


if __name__ == "__main__":
    unittest.main()
