"""Official finite-horizon return support; target transform is not a model input."""
import numpy as np

def lower_bound(count,horizon):
    if type(horizon)is not int or horizon<=0 or not 0<=count<=horizon:raise ValueError('Invalid official horizon')
    return -1+np.arange(count+1,dtype=np.float64)/(2*horizon)

def target_bins(returns,horizon):
    returns=np.asarray(returns,dtype=np.float64);lower=lower_bound(len(returns)-1,horizon)
    u=(returns-lower)/(-lower)
    if not np.isfinite(u).all() or (u < -1e-12).any() or (u > 1+1e-12).any():raise ValueError('Illegal target')
    return np.floor(np.clip(u,0,1)*200+.5).astype(np.int64)

def decode_mean(u,horizon):
    u=np.asarray(u,dtype=np.float64)
    if not np.isfinite(u).all():raise ValueError('Nonfinite probabilities')
    lower=lower_bound(len(u)-1,horizon)
    return lower+(-lower)*np.clip(u,0,1)

def threshold(advantages):
    return max(1e-7,float(np.percentile(advantages,60)))
