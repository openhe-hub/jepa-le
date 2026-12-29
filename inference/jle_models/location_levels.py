"""Decompose the four supplied levels of a V-JEPA 2.1 map, keeping the predictor fixed."""

import numpy as np
import torch
from torch.nn import functional as F

from .base import mask_for
from .location import MODES, aggregate, forecast, tokens


def decompose(x,y,width):
    if x.ndim!=3 or y.shape!=x.shape or x.shape[-1]!=4*width:
        raise ValueError('Four matching supervision levels required')
    # Global cosine equals the norm-product-weighted contributions of the four levels.
    a,b=(tokens(v) for v in (x,y))
    z=(a*b).sum(-1)
    a,b=(v.reshape(*v.shape[:-1],4,width) for v in (a,b))
    sizes=a.norm(dim=-1)*b.norm(dim=-1)
    if (sizes<=0).any():
        raise ValueError('A zero supervision block has no direction')
    local=(F.normalize(a,dim=-1)*F.normalize(b,dim=-1)).sum(-1)
    torch.testing.assert_close((local*sizes).sum(-1),z,rtol=1e-10,atol=1e-11)
    avg_diff=float((local.mean(-1)-z).abs().max().item())
    return 1-z,1-local,avg_diff


def map_record(engine,item):
    images,visible=item['rgb'],item['visible']
    if images.dtype!=np.uint8 or images.shape!=(2,16,256,256,3) or visible.shape!=(16,16):
        raise ValueError('Unexpected input bank')
    grid=engine.a.grid
    valid=mask_for(visible,grid)
    if not valid.any() or grid!=24:
        raise ValueError('Expected occupied 24 x 24 grid')
    prefix=np.ascontiguousarray(images[:,:8])
    pred=forecast(engine,prefix)
    hold=np.tile(prefix[:,-2:],(1,2,1,1,1))
    tv=np.concatenate([hold,prefix[:,4:],images[:,8:12]])
    obs=np.concatenate([np.zeros_like(tv).repeat(2,axis=1),tv],axis=1)
    origin,pred['observed'],pred['truth']=engine.encode(obs,'future').chunk(3)
    entries={}
    for mode in MODES:
        dist,levels,err=decompose(origin,pred[mode],engine.a.width)
        global_map=aggregate(dist,valid,grid)
        level=[aggregate(levels[:,:,i],valid,grid) for i in range(4)]
        entries[mode]=dict(combined=global_map,levels=level,unweighted_gap=err)
    return dict(measurements=entries,occupied=int(valid.sum()))
