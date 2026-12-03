"""Episode-local causal current + lag4/lag12 deltas; no future/time/outcome."""
import torch

def causal_features(x):
    if x.ndim!=2 or x.shape[1]!=592:raise ValueError('Expected episode observations x592')
    t=torch.arange(len(x),device=x.device)
    return torch.cat((x,x-x[(t-4).clamp_min(0)],x-x[(t-12).clamp_min(0)]),dim=1)
