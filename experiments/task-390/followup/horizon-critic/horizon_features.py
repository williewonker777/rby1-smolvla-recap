"""Critic-only official finite-horizon clock; never infer termination from length."""
import torch

def horizon_features(x,horizon):
    if x.ndim!=2 or x.shape[1]!=592 or type(horizon)is not int or horizon<=0:
        raise ValueError('Expected observations x592 and fixed official task horizon')
    clock=torch.arange(len(x),dtype=x.dtype,device=x.device)[:,None]/horizon
    return torch.cat((x,clock),dim=1)
