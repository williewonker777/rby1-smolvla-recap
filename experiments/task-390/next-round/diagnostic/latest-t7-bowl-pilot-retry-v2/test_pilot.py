"""CPU-only actual TRAIN trace and isolated terminal-gate regression tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pilot as p


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.horizon, cls.h, cls.c, _ = p.physical.physical("T7", 4032)

    def test_actual_exact_stock_grid(self):
        self.assertEqual(self.horizon, 1254)
        self.assertIsNone(self.a["cut"])
        self.assertEqual(self.a["error"], 0)
        self.assertEqual(next(t for t in range(1254) if p.grid_guard(self.h[:t+1], self.c[:t+1], "T7")), 450)
        _, reg = p.binding()
        self.assertEqual(reg["first_measured_guard"]["action_index"], 450)
        self.assertFalse(reg["evaluation_use"])

    def test_real_live_history_type_same_first_trigger(self):
        # The real collector supplies a list of NumPy rows, not a 2D ndarray.
        self.assertIsNone(p.grid_guard(list(self.h[:201]), self.c[:201], "T7"))
        actual_live = p.grid_guard(list(self.h[:451]), self.c[:451], "T7")
        self.assertEqual(actual_live, p.grid_guard(self.h[:451], self.c[:451], "T7"))
        self.assertEqual(p.first_trigger(list(self.h), self.c, p.grid_guard), (450, actual_live))

    def test_old_operational_abort_had_zero_teacher_actions(self):
        proof = p.operational_abort()
        self.assertEqual(proof["previous_prefix_only_images_per_camera"], 200)
        self.assertEqual(proof["prior_teacher_actions"], 0)
        self.assertEqual(proof["first_permitted_cut"], 450)

    def test_time_alone_never_sufficient(self):
        h, c = self.h[:451].copy(), copy.deepcopy(self.c[:451])
        h[-9:, 0] = 1
        self.assertIsNone(p.grid_guard(h, c, "T7"))
        self.assertIsNone(p.grid_guard(self.h[:451], c, "T9"))
        c[-1]["inside"] = True
        self.assertIsNone(p.grid_guard(self.h[:451], c, "T7"))

    def test_recovery_safety_helpers(self):
        from recovery import entry_ok, held_ok, deposit_ok
        tcp = np.array([.46, .37, 1.14])
        bowl = np.array([.45, .51, .75])
        self.assertTrue(entry_ok(tcp, bowl, bowl, 1.))
        self.assertFalse(entry_ok(tcp, bowl, bowl, .98))
        self.assertFalse(entry_ok(tcp, bowl+.01, bowl, 1.))
        self.assertFalse(held_ok(tcp, bowl, bowl))
        self.assertTrue(held_ok(bowl+.06, bowl+.06, bowl))
        self.assertTrue(deposit_ok(True, bowl, bowl))
        self.assertFalse(deposit_ok(False, bowl, bowl))

    def test_recorded_entry_geometry(self):
        self.assertTrue(all(c["opened"] for c in self.c[139:]))
        self.assertFalse(any(c["inside"] for c in self.c))
        self.assertGreater(self.h[450, 3], 1.13)
        # Recorded replay does not contain orientation; it remains a live gate.
        self.assertNotIn("upright_cos", self.c[450])
        self.assertEqual(p.grid_guard(self.h[:451], self.c[:451], "T7")["remaining_actions"], 804)

    def test_empty_lift_aborts_without_carry_or_drawer_command(self):
        import types
        import recovery
        class Env:
            grip_open = {"left": False, "right": False}
            pos = np.array([.46, .37, 1.14])
            bowl = np.array([.45, .51, .75, .78])
            def tcp(self, side): return self.pos.copy(), np.eye(3)
            def object_center(self, name): return self.bowl.copy()
            def drawer_travel(self, name): return .1947
        class Oracle:
            env = Env()
            active = {"left": False, "right": False}
            stages = []
            def move(self, side, pos, rotation=None, **kw):
                self.stage = kw["stage"]
                self.stages.append(self.stage)
                self.env.pos = np.asarray(pos)
                yield
            def grip(self, side, closed, duration, **kw):
                self.stage = kw["stage"]
                self.stages.append(self.stage)
                yield
        o = Oracle()
        fake = types.SimpleNamespace(UP=np.array([0.,0.,1.]), T7_CLEAR=np.array([.3,.45,1.1]),
             tilt_frame=lambda *a: (None, np.eye(3)), size_of=lambda *a: np.array([.14,.14,.06]),
             place_held=Mock(side_effect=AssertionError("empty lift must not carry")))
        with patch.dict("sys.modules", {"oracle":fake}), patch.object(recovery, "upright_cos", return_value=1.):
            g = recovery.recovery_plan(o, {"bowl":o.env.bowl[:3].copy(), "progress":.1947}, lambda env:{"opened":True,"inside":False})
            for _ in range(15):
                next(g)
            self.assertEqual(o.stage, "t7_bowl_guard_abort:empty_lift")
            self.assertFalse(any(stage.startswith("drawer:") for stage in o.stages))
            fake.place_held.assert_not_called()

    def test_active_rejected_without_result_read(self):
        ev = Mock()
        with self.assertRaisesRegex(ValueError, "active"):
            p.scientific_gate(ev, lambda: True)
        ev.verify_result.assert_not_called()

    def test_green_operational_unknown_rejected(self):
        for status in ("completed_no_promotion", "operational", "pending"):
            ev = Mock()
            ev.verify_result.return_value = dict(status=status, phase="development")
            with self.assertRaises(ValueError):
                p.scientific_gate(ev, lambda: False)
            ev.scores.assert_not_called()

    def test_terminal_scientific_must_reproduce(self):
        with tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
            path = Path(tmp) / "terminal.json"
            totals = {"candidate": 17, "R1": 21, "B0": 23}
            path.write_text(json.dumps(dict(detail=dict(totals=totals, criterion_passed=False))))
            ev = Mock()
            ev.verify_result.return_value = dict(status="scientific", phase="development", path=str(path))
            ev.plan.return_value = ({}, {})
            ev.scores.side_effect = lambda phase, name, r, plan: (None, totals[name])
            self.assertEqual(p.scientific_gate(ev, lambda: False)["terminal"], str(path))
            totals["candidate"] = 24
            with self.assertRaisesRegex(ValueError, "not reproduced"):
                p.scientific_gate(ev, lambda: False)

    def test_confirmation_rejection_requires_actual_paired_failure(self):
        with tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
            path = Path(tmp) / "terminal.json"
            path.write_text(json.dumps(dict(detail=dict(passed=False, candidate_vs_R1_pp=[4., -1.], candidate_vs_B0_pp=[0., -1.]))))
            ev = Mock()
            ev.verify_result.return_value = dict(status="scientific", phase="confirmation", path=str(path))
            ev.plan.return_value = ({}, {})
            ev.scores.side_effect = lambda phase, name, r, plan: (np.array([1]), {"candidate":24,"R1":21,"B0":23}[name])
            ev.paired.side_effect = [(4., -1.), (0., -1.)]
            self.assertEqual(p.scientific_gate(ev, lambda: False)["terminal"], str(path))
            ev.paired.side_effect = [(6., 1.), (1., 0.)]
            with self.assertRaisesRegex(ValueError, "not reproduced"):
                p.scientific_gate(ev, lambda: False)

    def test_run_cannot_consume_trial_while_active(self):
        with patch.object(p, "read_registration", return_value=({}, {})), patch.object(p, "official_active", return_value=True):
            with self.assertRaisesRegex(ValueError, "active"):
                p.run(p.PARENT, p.OUTPUT)
        self.assertFalse(p.STARTED.exists())
        self.assertFalse(p.OUTPUT.exists())

    def test_direct_launch_not_metered(self):
        with self.assertRaises(ValueError):
            p.require_meter()


if __name__ == "__main__":
    unittest.main()
