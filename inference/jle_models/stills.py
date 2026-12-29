"""Single-image features of the video encoders and DINOv2.

Each frame is encoded on its own. Video encoders see the frame twice, the way
V-JEPA 2-AC feeds single images. Nothing is predicted here.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .base import mask_for, tensorize


@torch.inference_mode()
def features(a, rgb, visible):
    assert rgb.dtype == np.uint8 and rgb.shape[1:] == (256, 256, 3)
    valid = mask_for(visible, a.grid)
    out = []
    for chunk in np.array_split(rgb, math.ceil(len(rgb) / 8)):
        x = tensorize(np.ascontiguousarray(chunk[:, None]), a.size)
        if a.key == "dino":
            z = a.model.forward_features(x[:, 0])[:, a.model.num_prefix_tokens :]
        else:
            z = a.encode(x.repeat(1, 2, 1, 1, 1), a.target if a.native else a.model, None)
        assert z.shape[:2] == (len(chunk), a.grid**2), z.shape
        out.append(F.layer_norm(z[..., -a.width :].float(), (a.width,))[:, valid])
    return torch.cat(out)
