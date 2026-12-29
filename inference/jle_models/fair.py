"""Prediction and the two target paths for the native V-JEPA predictors.

`future`: only the future frames reach the target encoder.
`clip`: the target encoder reads history and future, the future slots are selected afterwards.
"""


import numpy as np
import torch
import torch.nn.functional as F

from .base import Adapter, indices, tensorize

BLANK = (124, 116, 104)


def layer(z, width):
    """Per-level layer norm, as applied to targets in the upstream training loop."""
    y = z.float().reshape(*z.shape[:-1], -1, width)
    return F.layer_norm(y, (width,)).flatten(-2)


class Scorer:
    def __init__(self, key):
        self.a = Adapter(key)
        assert self.a.native
        self.n = self.a.grid**2
        blank = np.full((1, 8, 256, 256, 3), BLANK, dtype=np.uint8)
        with torch.inference_mode():
            self.blank = self.predict(blank)

    def predict(self, past):
        """Raw predictor output for future slots 4 and 5, shape [b, 2n, d]."""
        a = self.a
        x = tensorize(np.ascontiguousarray(past), a.size)
        b = len(x)
        ix, iy = indices(b, 0, 4, self.n), indices(b, 4, 6, self.n)
        z = a.encode(x, a.model, ix)
        y = a.predictor(z, ix, iy, mask_index=0)
        if isinstance(y, tuple):
            y = y[0]
        assert y.shape[:2] == (b, 2 * self.n)
        return y.float()

    def encode(self, clip, path):
        """Target-encoder tokens of slots 4 and 5 under the named path, layer-normed."""
        a = self.a
        x = tensorize(np.ascontiguousarray(clip), a.size)
        b = len(x)
        if path == "future":
            # Tokens of the first four slots are dropped before the transformer blocks.
            z = a.encode(x, a.target, indices(b, 4, 6, self.n))
        else:
            z = a.encode(x, a.target, None)
            assert z.shape[1] == 6 * self.n, z.shape
            z = z[:, 4 * self.n :]
        assert z.shape[:2] == (b, 2 * self.n)
        return layer(z, a.width)
