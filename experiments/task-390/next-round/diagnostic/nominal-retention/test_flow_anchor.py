import unittest

import torch

import flow_anchor as a


class NominalRetentionTests(unittest.TestCase):
    def test_only_nominal_valid_physical_output_changes_gradients(self):
        s = torch.zeros((2,50,32),requires_grad=True)
        data = torch.ones_like(s)
        data[:,5:,16:] = 7
        target = data.requires_grad_()
        pad = torch.ones((2,50),dtype=torch.bool)
        pad[:,0:2] = False
        nominal = torch.tensor([True,False])
        loss = a.masked_distance(s,target,pad,nominal)
        self.assertEqual(float(loss),1)
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertEqual(int(torch.count_nonzero(s.grad)),2*16)
        self.assertEqual(int(torch.count_nonzero(s.grad[1])),0)

    def test_all_pad_report_has_zero_loss_and_gradient(self):
        s = torch.ones((1,50,32),requires_grad=True)
        t = torch.ones_like(s)*3
        loss = a.masked_distance(s,t,torch.ones((1,50),dtype=torch.bool),torch.tensor([True]))
        self.assertEqual(float(loss),0)
        loss.backward()
        self.assertEqual(int(torch.count_nonzero(s.grad)),0)

    def test_only_token_fields_may_differ(self):
        s = {"action":torch.zeros((1,50,16)), "observation.state":torch.ones((1,16)),
             "observation.language.tokens":torch.tensor([[1,2,3]])}
        t = {**s,"observation.language.tokens":torch.tensor([[1,2,4]])}
        a.validate_views(s,t)
        with self.assertRaisesRegex(ValueError,"non-language"):
            a.validate_views(s,{**t,"observation.state":torch.zeros((1,16))})

    def test_mask_type_is_not_silently_broadcast(self):
        s = torch.zeros((1,50,32))
        with self.assertRaisesRegex(ValueError,"invalid retention masks"):
            a.masked_distance(s,s,torch.zeros((1,50)),torch.tensor([True]))


if __name__=="__main__":
    unittest.main()
