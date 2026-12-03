import ast
from pathlib import Path
import unittest
import numpy as np
import probe


class DiagnosticTests(unittest.TestCase):
    def test_source_compiles(self):
        ast.parse(Path(probe.__file__).read_text())

    def test_exact_teacher(self):
        teacher = np.zeros((25,16),dtype=np.float32)
        parent = np.ones((25,16),dtype=np.float32)
        metric = probe.core.metrics(teacher,parent,teacher,25)
        probe.verify_metric(metric,teacher,parent,teacher)
        self.assertEqual(metric['arm_RMSE_to_success_rad'],0)
        self.assertEqual(metric['repair_grip_mismatch_count'],0)
        self.assertEqual(metric['arm_RMSE_to_failed_parent_rad'],1)

    def test_strict_grip_threshold(self):
        a=np.zeros((25,16)); p=a.copy(); t=a.copy()
        a[:,14:]=.5; t[:,14:]=1
        metric=probe.core.metrics(a,p,t,25)
        probe.verify_metric(metric,a,p,t)
        self.assertEqual(metric['repair_grip_mismatch_count'],50)

    def test_detect_corrupt_metric(self):
        a=np.zeros((25,16)); metric=probe.core.metrics(a,a,a,25)
        metric['arm_RMSE_to_success_rad']=1
        with self.assertRaises(ValueError):
            probe.verify_metric(metric,a,a,a)

    def test_registered_timing_and_scope(self):
        reg=probe.core.load(probe.REG)
        self.assertEqual(len(reg['forks']),23)
        self.assertEqual(sum(f['teacher_actions'] for f in reg['forks']),9111)
        for f in reg['forks']:
            self.assertEqual(f['preceding_50_grid']%50,0)
            self.assertEqual(f['frame'],f['preceding_50_grid']+f['offset_in_50_grid'])
            self.assertGreater(min(25,50-f['offset_in_50_grid']),0)
            self.assertTrue(4035 <= f['seed'] <= 4039)


if __name__=='__main__':
    unittest.main()
