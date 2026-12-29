"""Where a prediction differs from repeating the last observed frames, on a fixed 4 x 4 layout.

All predictions are made before a target is read.
"""

import numpy as np
import torch
import torch.nn.functional as F

from .base import mask_for
from .fair import layer

MODES = ['prediction','last','shuffled','observed','truth']
T = 8


def forecast(s, history):
    if history.shape != (2,T,256,256,3):
        raise ValueError('Two histories of eight frames required')
    tail = np.repeat(history[:, -1:], T, axis=1)
    disorder = history[:, [4,5,2,3,0,1,6,7]]
    h = np.concatenate([history,tail,disorder])
    with torch.inference_mode():
        y = layer(s.predict(h),s.a.width)
    return dict(zip(MODES[:3],y.chunk(3)))


def tokens(z):
    return F.normalize(z.double(), dim=-1)


def aggregate(delta, mask, grid):
    # Fixed 4 x 4 spatial layout, averaged over forecast time. Also whole-frame.
    x = delta.reshape(len(delta),2,grid,grid).mean(1)
    counts = mask.reshape(grid,grid).double()
    valid = (x*counts).reshape(len(x),4,grid//4,4,grid//4).sum((2,4))
    denom = counts.reshape(4,grid//4,4,grid//4).sum((1,3))
    out = (valid / denom.clamp_min(1)).flatten(1)
    mean = (x*counts).sum((1,2))/counts.sum()
    return torch.cat([mean[:,None],out],dim=1).cpu().tolist()


@torch.inference_mode()
def record(s, item):
    frames, visible = item['rgb'], item['visible']
    if frames.shape!=(2,16,256,256,3) or frames.dtype!=np.uint8 or visible.shape!=(16,16):
        raise ValueError('Bad trajectory input')
    valid = mask_for(visible,s.a.grid)
    if not valid.any() or s.a.grid%4:
        raise ValueError('Invalid spatial layout')
    h = np.ascontiguousarray(frames[:,:8])
    z = forecast(s,h)
    # Same target encoder, same query slots, no history tokens in its transformer.
    hold = np.tile(h[:,-2:], (1,2,1,1,1))
    x = np.concatenate([hold,h[:,4:],frames[:,8:12]])
    x = np.concatenate([np.zeros_like(x).repeat(2,axis=1),x],axis=1)
    ref,z['observed'],z['truth'] = s.encode(x,'future').chunk(3)
    base = tokens(ref)
    truth = tokens(z['truth'])
    keep = valid.repeat(2)
    activity, cosine = {}, {}
    for k in MODES:
        a = tokens(z[k])
        activity[k]=aggregate(1-(base*a).sum(-1),valid,s.a.grid)
        cosine[k]=(truth*a).sum(-1)[:,keep].mean(-1).cpu().tolist()
    cosine['copy']=(truth*base).sum(-1)[:,keep].mean(-1).cpu().tolist()
    return dict(activity=activity,cosine=cosine,valid_tokens=int(valid.sum()))
