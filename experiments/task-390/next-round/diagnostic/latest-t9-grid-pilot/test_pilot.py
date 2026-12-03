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
        cls.a, cls.horizon, cls.h, cls.c, _ = p.physical.physical("T9", 4034)

    def test_actual_exact_stock_grid(self):
        self.assertEqual(self.horizon, 1044)
        self.assertIsNone(self.a["cut"])
        self.assertEqual(self.a["error"], 0)
        self.assertEqual([t for t in range(1044) if p.grid_guard(self.h[:t+1], self.c[:t+1], "T9")], [100, 150])
        _, reg = p.binding()
        self.assertEqual(reg["first_measured_guard"]["action_index"], 100)
        self.assertFalse(reg["evaluation_use"])

    def test_time_alone_never_sufficient(self):
        h, c = self.h[:101].copy(), copy.deepcopy(self.c[:101])
        h[-9:, 0] = 1
        self.assertIsNone(p.grid_guard(h, c, "T9"))
        self.assertIsNone(p.grid_guard(self.h[:101], c, "T7"))
        c[-1]["inside"] = True
        self.assertIsNone(p.grid_guard(self.h[:101], c, "T9"))

    def test_other_latest_case_not_broadened(self):
        _, _, h, c, _ = p.physical.physical("T9", 4032)
        self.assertFalse(any(p.grid_guard(h[:t+1], c[:t+1], "T9") for t in range(0, len(h), 50)))

    def test_teacher_measured_safety_helpers(self):
        v = np.array([0., 0., 1.])
        self.assertTrue(p.old.clear_ok(v, v, v, v, .16, .16))
        self.assertFalse(p.old.clear_ok(v, v, v+.01, v, .16, .16))
        self.assertFalse(p.old.held_ok(v, v, v))
        self.assertTrue(p.old.held_ok(v+.06, v+.06, v))
        self.assertFalse(p.old.deposited_ok(False, [0, 0, 1, 1.02], [0, 0, .98], .16, .16))
        self.assertTrue(p.old.deposited_ok(True, [0, 0, 1, 1.02], [0, 0, .98], .16, .16))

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
