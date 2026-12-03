import unittest
import torch
from causal_features import causal_features

class CausalTests(unittest.TestCase):
    def test_edges_and_lags(self):
        x=torch.arange(20).float()[:,None].repeat(1,592);z=causal_features(x)
        self.assertEqual(z.shape,(20,1776));self.assertEqual(z[0].sum(),0)
        self.assertEqual(z[3,592],3);self.assertEqual(z[9,592],4)
        self.assertEqual(z[9,1184],9);self.assertEqual(z[19,1184],12)
    def test_no_future_or_episode_leak(self):
        x=torch.randn(30,592);changed=x.clone();changed[11:]+=100
        torch.testing.assert_close(causal_features(x)[:11],causal_features(changed)[:11])
        torch.testing.assert_close(causal_features(x[:1])[:,592:],torch.zeros(1,1184))
    def test_prefix_equivalence(self):
        x=torch.randn(30,592)
        torch.testing.assert_close(causal_features(x[:13]),causal_features(x)[:13])
if __name__=='__main__':unittest.main()
