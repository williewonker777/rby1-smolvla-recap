"""CPU evidence tests; never open official evaluation outcomes or start physics."""
import ast
from pathlib import Path
import unittest

import numpy as np
import preflight as p


class PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.screen = p.load(p.HERE / 'static-screen.json')
        cls.arrays, cls.context, cls.manifest = p.exact_inputs()

    def test_exact_source_hashes(self):
        self.assertEqual(self.screen['script_sha256'], p.sha(Path(p.__file__)))
        self.assertEqual(self.screen['evidence_sha256'], p.sha(p.EVIDENCE))
        for name, digest in self.screen['source_sha256'].items():
            self.assertEqual(p.sha(Path(name)), digest, name)

    def test_native_original_full_release(self):
        self.assertEqual((p.SEED, p.CUT, p.HORIZON), (4038, 150, 428))
        self.assertEqual(self.manifest['fps'], 15)
        self.assertEqual(self.manifest['n_action_steps'], 50)
        self.assertEqual(self.arrays['diagnostics'].shape, (428, 13))
        self.assertFalse(self.arrays['controller'].any())
        self.assertLess(abs(self.context[150]['progress']), 1e-12)
        self.assertGreater(self.context[78]['progress'], .35)

    def test_old_partial_slip_guard_still_refuses(self):
        h = self.arrays['diagnostics']
        self.assertIsNone(p.old_module().failure_evidence(list(h[:151]), self.context[:151], 'T6'))

    def test_static_screen_is_not_physical_admission(self):
        s = self.screen
        self.assertIs(s['launch_authorized'], False)
        self.assertIs(s['no_selected_pose_physically_verified'], True)
        self.assertEqual(s['new_physical_rollouts'], 0)
        self.assertEqual(len(s['sampled_poses']), 55)
        self.assertTrue(all(not r['proxy_open_45mm_hits'] for r in s['sampled_poses']))
        self.assertLess(max(r['position_error_m'] for r in s['sampled_poses']), .001)
        self.assertEqual(s['exact_remaining_actions'], 278)
        self.assertEqual(s['total_declared_generator_count_estimate'], 251)
        # The authored transform includes scale; this is not a unit live axis.
        self.assertGreater(np.linalg.norm(s['authored_joint_axis_robot']), 1.5)

    def test_failure_is_closed_and_explicit(self):
        with self.assertRaisesRegex(ValueError, 'refused'):
            p.need(False, 'refused')
        decision = p.load(p.HERE / 'admission.json')
        self.assertEqual(decision['status'], 'disabled_missing_live_safety_grounding')
        self.assertFalse(decision['registration_allowed'])
        self.assertFalse(decision['physical_start_allowed'])
        self.assertFalse(decision['automatic_ingestion_allowed'])
        self.assertGreater(len(decision['blocking_gaps']), 3)

    def test_no_physics_or_execution_entrypoint(self):
        tree = ast.parse(Path(p.__file__).read_text())
        imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
        modules = [n.module for n in imports if isinstance(n, ast.ImportFrom)]
        modules += [a.name for n in imports if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse(any(n and n.split('.')[0] in {'isaacsim', 'omni', 'sim_env', 'subprocess'} for n in modules))
        self.assertFalse((p.HERE / 'run.bash').exists())
        self.assertFalse((p.HERE / 'registration.json').exists())


if __name__ == '__main__':
    unittest.main()
