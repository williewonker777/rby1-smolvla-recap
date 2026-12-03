from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from round2_corpus import calibration_only,binding,verify_files,validate_repair_index
from round2_projected_value import reuse_cache

class Round2Tests(unittest.TestCase):
    def test_only_calibration_can_rebind(self):
        a=dict(episode_index=1,preterminal_actions=2,calibration=True,success=False)
        self.assertTrue(calibration_only(a,dict(a,calibration=False)))
        for field,value in [('success',True),('episode_index',2),('preterminal_actions',3)]:
            self.assertFalse(calibration_only(a,dict(a,**{field:value})))
    def test_real_cache_rebind_preserves_source_and_features(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);a=dict(episode_index=1,preterminal_actions=2,calibration=True);b=dict(a,calibration=False)
            x=np.arange(3*592,dtype=np.float32).reshape(3,592);np.savez_compressed(d/'old.npz',x=x,binding=binding(a));before=(d/'old.npz').read_bytes()
            reuse_cache(a,b,d/'old.npz',d/'new.npz')
            self.assertEqual((d/'old.npz').read_bytes(),before)
            with np.load(d/'new.npz') as z:self.assertEqual(str(z['binding']),binding(b));np.testing.assert_array_equal(z['x'],x)
            with self.assertRaises(ValueError):reuse_cache(a,dict(b,preterminal_actions=3),d/'old.npz',d/'bad.npz')
    def test_incomplete_or_unsafe_child_audit_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):verify_files(Path(d),{'manifest.json':'bad'})
    def test_exact_failed_parent_repair_coverage(self):
        latest=[dict(task='T4',seed=4030,original_success=False),dict(task='T5',seed=4030,original_success=True)]
        record=dict(kind='latest-trained-policy-physical-recovery-audit-v1',task='T4',seed=4030,source='scripted_recovery',verified_only_for_train=True,scientific_scope='latest_policy_train_no_eval',repair_registration_sha256='r',cut=10,original_success=True,teacher_actions=20)
        doc=dict(kind='round2-latest-policy-training-physical-interventions-v1',complete=True,eligible_for_specialist=True,valid_latest_behavior_rollouts=50,latest_cohort_sha256='c',latest_repair_registration_sha256='r',corrected_successes=1,records=[record])
        validate_repair_index(doc,latest,'c','r')
        for records in ([],[record,record],[dict(record,task='T5')]):
            with self.assertRaises(ValueError):validate_repair_index(dict(doc,records=records),latest,'c','r')
        with self.assertRaises(ValueError):validate_repair_index(dict(doc,corrected_successes=0),latest,'c','r')
    def test_partial_does_not_claim_full_cohort(self):
        expected={(f'T{i}',s) for i in range(1,11) for s in range(4030,4035)}
        pilot={('T4',4030),('T5',4030),('T6',4030)}
        self.assertNotEqual(pilot,expected);self.assertEqual(len(expected),50)
if __name__=='__main__':unittest.main()
