"""Direct and fed-back prediction with the native V-JEPA predictors."""


import numpy as np
import torch

from .base import Adapter, indices, mask_for, tensorize
from .fair import layer

NATIVE = ("v2l", "v2g", "v21g")


def gram(named):
    """Inner products per element, so any distance or difference can be formed later."""
    flat = torch.stack([v.double().flatten() for v in named.values()])
    return dict(names=list(named), gram=(flat @ flat.T / flat.shape[1]).cpu().numpy().tolist())


class Video:
    def __init__(self, key):
        self.a = Adapter(key)
        assert self.a.native
        self.n = self.a.grid**2

    def context(self, x, slots):
        ix = indices(len(x), 0, slots, self.n)
        return self.a.encode(x, self.a.model, ix), ix

    def ahead(self, z, ix, first, last):
        y = self.a.predictor(z, ix, indices(len(z), first, last, self.n), mask_index=0)
        if isinstance(y, tuple):
            y = y[0]
        assert y.shape[:2] == (len(z), (last - first) * self.n)
        return y.float()

    def target(self, clip):
        """Layer-normed target tokens of the whole clip, by slot."""
        x = tensorize(np.ascontiguousarray(clip), self.a.size)
        z = layer(self.a.encode(x, self.a.target, None), self.a.width)
        return z.reshape(len(x), -1, self.n, z.shape[-1])


    @torch.inference_mode()
    def ladder(self, rgb, visible, names):
        a = self.a
        keep = mask_for(visible, a.grid).repeat(2)
        out = {}
        for h, clip in zip(names, rgb):
            x = tensorize(np.ascontiguousarray(clip[None]), a.size)
            z2, i2 = self.context(x[:, :4], 2)
            z4, i4 = self.context(x[:, :8], 4)
            step = self.ahead(z2, i2, 2, 4)
            fed = {
                "jump": self.ahead(z2, i2, 4, 6),
                "fed": self.ahead(torch.cat([z2, step.to(z2.dtype)], 1), i4, 4, 6),
                "fed_normed": self.ahead(torch.cat([z2, layer(step, a.width).to(z2.dtype)], 1), i4, 4, 6),
                "given": self.ahead(z4, i4, 4, 6),
                "step": step,
            }
            for k, v in fed.items():
                out[f"{h}:{k}"] = layer(v[0], a.width)[keep]
                out[f"{h}:{k}_raw"] = v[0][keep]
            holds = clip[[0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3]]
            t = self.target(np.stack([clip, holds]))
            out[h + ":t1"], out[h + ":t2"] = t[0, 2:4].flatten(0, 1)[keep], t[0, 4:6].flatten(0, 1)[keep]
            out[h + ":hold1"], out[h + ":hold2"] = t[1, 2:4].flatten(0, 1)[keep], t[1, 4:6].flatten(0, 1)[keep]
        return dict(flat=gram(out))
