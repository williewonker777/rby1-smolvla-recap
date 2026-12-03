import unittest
import torch
from horizon_features import horizon_features

class HorizonTests(unittest.TestCase):
    def test_official_horizon_not_observed_length(self):
        x=torch.randn(31,592);short=horizon_features(x[:12],100);long=horizon_features(x,100)
        torch.testing.assert_close(short,long[:12]);self.assertAlmostEqual(short[-1,-1].item(),.11,places=6)
        self.assertEqual(short[0,-1],0)
    def test_no_future(self):
        x=torch.randn(31,592);y=x.clone();y[10:]+=999
        torch.testing.assert_close(horizon_features(x,100)[:10],horizon_features(y,100)[:10])
    def test_same_official_clock_for_any_content(self):
        a=horizon_features(torch.zeros(21,592),200);b=horizon_features(torch.ones(21,592),200)
        torch.testing.assert_close(a[:,-1],b[:,-1]);self.assertAlmostEqual(a[-1,-1].item(),.1,places=6)
    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):horizon_features(torch.zeros(1,592),0)
if __name__=='__main__':unittest.main()
