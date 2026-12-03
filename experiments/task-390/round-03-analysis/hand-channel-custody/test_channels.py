from collections import Counter
import unittest
import numpy as np

from channels import split,resolution,material


class Verify(unittest.TestCase):
    def test_threshold_masks_not_pooled_with_unchanged(self):
        raw=np.zeros((3,16));teacher=raw.copy();pred=raw.copy()
        teacher[:2,15]=[1,.5]
        pred[0,15]=.5
        pred[1:,14]=[1,0]
        x=split(pred,raw,teacher)
        self.assertEqual(x["left"]["teacher_switch_misses"],1)
        self.assertEqual(x["left"]["changed_controls"],1)
        self.assertEqual(x["left"]["missed_0_to_1"],1)
        self.assertEqual(x["right"]["teacher_unchanged_misses"],1)

    def test_count_directions_and_motion(self):
        raw=np.ones((2,16));teacher=raw.copy();pred=raw.copy();teacher[:,14]=0;pred[0,14]=0
        x=split(pred,raw,teacher)
        self.assertEqual(x["right"]["original_1_teacher_0"],2)
        self.assertEqual(x["right"]["missed_1_to_0"],1)
        self.assertEqual(resolution(Counter(a=1,b=0,c=0),Counter(a=0,b=1,c=0)),
                         dict(R5_fewer_switch_misses=1,R5_more_switch_misses=1,tied=1,families_eligible=3))
        with self.assertRaises(ValueError): split(raw,raw[:1],raw)

    def test_actual_all_reconciliation_wholly_train(self):
        r=material()
        self.assertEqual(len(r["paired_rows"]),184)
        self.assertEqual(r["verified_physical_train_families"],23)
        self.assertTrue(r["at_fork_is_hypothetical_off_clock"] and r["not_heldout_or_closed_loop_evidence"])


if __name__=="__main__":
    unittest.main()
