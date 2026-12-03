"""Focused CPU checks; does not create geometry/training outputs."""
import json
import unittest
from pathlib import Path
import numpy as np
import witness as w

class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=w.read(w.O/'witness.json')
        cls.g=w.Geometry()
    def test_unchanged_inputs_and_scope(self):
        r=self.report
        self.assertEqual(r['script_sha256'],w.sha(w.O/'witness.py'))
        self.assertTrue(r['no_physics_executed'] and r['train_only'])
        self.assertEqual(r['new_training_rows'],0)
        for c in r['cases']:
            p=w.N/f"repairs/train/T4/seed-{c['seed']}"
            self.assertEqual(c['manifest_sha256'],w.sha(p/'manifest.json'))
            self.assertEqual(c['execution_sha256'],w.sha(p/'execution.npz'))
            self.assertEqual(c['audit_sha256'],w.sha(w.N/f"replay-audits/T4-{c['seed']}.json"))
    def test_measured_regression_not_label(self):
        for c in self.report['cases']:
            p=w.N/f"repairs/train/T4/seed-{c['seed']}"
            with np.load(p/'execution.npz',allow_pickle=False) as z:
                q=np.array([json.loads(x)['progress'] for x in z['fixture_context']])
                cut=c['cut'];stop=c['rejection_frame']
                self.assertAlmostEqual(c['approach_regression_m'],q[cut]-q[stop],places=14)
                self.assertGreater(c['approach_regression_m'],.011)
                self.assertLess(c['approach_regression_m'],.012)
                self.assertTrue(np.all(z['controller'][cut:]==1))
                self.assertFalse(w.read(p/'manifest.json')['success_original'])
                self.assertFalse(w.read(p/'manifest.json')['train_eligible'])
    def test_arm_mapping_reproduces_TCP_but_does_not_measure_fingers(self):
        for c in self.report['cases']:
            p=w.N/f"repairs/train/T4/seed-{c['seed']}"
            with np.load(p/'execution.npz',allow_pickle=False) as z:
                t=c['rejection_frame']
                for aperture in w.APERTURES:
                    config=self.g.config(z['states'][t],aperture)
                    self.g.r.fk(config)
                    np.testing.assert_allclose(self.g.r.pose('left').translation,z['diagnostics'][t,1:4],atol=1e-9,rtol=0)
                    np.testing.assert_allclose(config[self.g.fids],[-aperture,aperture],atol=0,rtol=0)
    def test_different_finger_proxy_changes_contact_explanation(self):
        for c in self.report['cases']:
            row=c['measured_arms_proxy_fingers'][-1]
            proxies={x['proxy_aperture_m']:x['hits_1mm'] for x in row['aperture_proxies']}
            self.assertTrue(any('Collider4_' in shape for _,shape in proxies[.045]))
            self.assertFalse(any('Collider4_' in shape for _,shape in proxies[.035]))
            self.assertTrue(any('Collider1_' in shape for _,shape in proxies[.035]))
    def test_candidate_endpoint_and_path_limits(self):
        for c in self.report['cases']:
            q=c['unchanged_prior_candidate']
            self.assertEqual(q['offset_m'],[-.020,-.010,.010])
            self.assertEqual(q['beta'],40);self.assertEqual(q['gamma'],40)
            self.assertLess(q['endpoint_position_error_m'],.001)
            self.assertLess(q['endpoint_rotation_error_rad'],.003)
            self.assertGreater(q['endpoint_joint_margin_rad'],.45)
            self.assertEqual(len(q['path']),40)
            self.assertTrue(q['nominal_path_clear_1mm'])
            self.assertFalse(q['sensitivity_path_clear_1mm'])
            for x in q['path']:
                self.assertFalse(x['proxy_apertures'][1]['hits_2mm'])
            self.assertTrue(q['endpoint_proxy_apertures'][-1]['hits_1mm'])
    def test_nominal_cooked_physics_success_is_not_claimed(self):
        for c in self.report['cases']:
            q=c['unchanged_prior_candidate']
            self.assertEqual(c['actual_stop']['drawer_stop'],'progress_regressed')
            self.assertEqual(q['remaining_original_actions'],516-c['cut'])
            self.assertGreater(q['remaining_original_actions']/15,q['approach_seconds_estimate'])
            self.assertEqual(c['fk_max_error_m'],0)
        self.assertIn('No actual contact forces',self.report['limits'][0])

if __name__=='__main__': unittest.main(verbosity=2)
