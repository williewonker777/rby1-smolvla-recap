import unittest
import numpy as np
import torch
from legal_support import lower_bound,target_bins,decode_mean,threshold
from horizon_features import horizon_features

class SupportTests(unittest.TestCase):
    def test_support_and_failed_terminal_math(self):
        for h in (50,428,1296):
            lower=lower_bound(h,h);target=(-(h-np.arange(h+1))-h)/(2*h)
            np.testing.assert_allclose(target,lower,rtol=0,atol=1e-15);np.testing.assert_array_equal(target_bins(target,h),np.zeros(h+1,int))
            v=decode_mean(np.linspace(0,1,h+1),h)
            self.assertTrue(np.all(v>=lower));self.assertTrue(np.all(v<=0))
            tail_adv=target[h-50:h]-v[h-50:h]
            self.assertTrue(np.all(tail_adv<=1e-15));self.assertFalse(np.any(tail_adv>threshold(tail_adv)))
    def test_success_target_transform(self):
        n,h=17,100;ret=-(n-np.arange(n+1))/(2*h);low=lower_bound(n,h)
        u=(ret-low)/(-low);np.testing.assert_allclose(decode_mean(u,h),ret,atol=1e-15)
        self.assertEqual(target_bins(ret,h)[-1],200)
    def test_threshold_does_not_force_positive_class(self):
        self.assertEqual(threshold(np.zeros(100)),1e-7)
        self.assertFalse((np.zeros(100)>threshold(np.zeros(100))).any())
    def test_clock_causal_length_invariant(self):
        x=torch.randn(30,592)
        torch.testing.assert_close(horizon_features(x[:12],100),horizon_features(x,100)[:12])
        y=x.clone();y[12:]+=100
        torch.testing.assert_close(horizon_features(x,100)[:12],horizon_features(y,100)[:12])
    def test_invalid_support_target(self):
        with self.assertRaises(ValueError):target_bins(np.full(11,-1.1),100)
if __name__=='__main__':unittest.main()
