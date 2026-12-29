"""First-generation V-JEPA with the same two target paths.

Keep the model's 16-frame position grid. The extra suffix is dropped before
attention and cannot shift any scored position. Mask index zero is fixed.
"""

from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .base import indices, load, tensorize
from .fair import BLANK, layer
from .speed import COLS, GRAM, ROWS, record
from .prepare import require
from .source import SOURCES, upstream

WEIGHTS = dict(
    key="v1l", file="vitl16.pth.tar", url="https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar",
    bytes=5143105394, sha256="0cd3bfce97d04891a31eac70d573ef94f423d858a6b0dc0b3ddf5f8d00b33fe4",
    license="cc-by-nc-4.0", source_revision=SOURCES["jepa"]["revision"],
)


def to_grid(images):
    """Keep all positions at native indices regardless of the number of valid frames."""
    if images.shape[1] not in (8, 12):
        raise ValueError("Expected 8 or 12 frames")
    return F.pad(images.transpose(1, 2), (0, 0, 0, 0, 0, 16 - images.size(1)))


def restore(model, state):
    return load(model, {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()})


class V1Scorer:
    def __init__(self, root):
        p = root / "v1l" / WEIGHTS["file"]
        require(p, WEIGHTS["sha256"], WEIGHTS["bytes"])
        state = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
        self.a = SimpleNamespace(grid=14, size=224, width=1024)
        self.n = 196
        base = dict(img_size=224, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True)
        with upstream(root, "jepa") as source:
            vit = source("src/models/vision_transformer.py")
            pred = source("src/models/predictor.py")
            self.model = restore(vit.vit_large(**base), state["encoder"])
            self.target = restore(vit.vit_large(**base), state["target_encoder"])
            net = pred.vit_predictor(
                **base, use_mask_tokens=True, num_mask_tokens=2, zero_init_mask_tokens=True,
                embed_dim=1024, predictor_embed_dim=384, depth=12, num_heads=16,
            )
            self.predictor = restore(net, state["predictor"])
        self.info = dict(
            **WEIGHTS, parameters=sum(p.numel() for p in self.model.parameters()),
            grid=14, width=1024, size=224, task_family="masked_latent_completion",
        )
        self.metadata = dict(
            rows=ROWS, cols=COLS, gram_names=GRAM, blank=list(BLANK),
            primary="clip_cos", mask_index=0, num_frames=16, history_frames=8, score_frames=4,
            dropped_suffix=4,
        )
        with torch.inference_mode():
            self.blank = self.predict(np.full((1, 8, 256, 256, 3), BLANK, dtype=np.uint8))

    def predict(self, past):
        x = to_grid(tensorize(np.ascontiguousarray(past), self.a.size))
        observed = indices(len(x), 0, 4, self.n)
        wanted = indices(len(x), 4, 6, self.n)
        z = self.model(x, observed)
        # Predicted tokens are initialized exclusively from the learned mask token.
        return self.predictor(z, None, observed, wanted, mask_index=0).float()

    def encode(self, clips, path):
        x = to_grid(tensorize(np.ascontiguousarray(clips), self.a.size))
        start = {"clip": 0, "future": 4}[path]
        z = self.target(x, indices(len(x), start, 6, self.n))[:, -2 * self.n:]
        return layer(z, self.a.width)

    def record(self, item):
        rgb = item["rgb"]
        if not np.array_equal(rgb[:, 7], rgb[:, 15]):
            raise ValueError("Last frame differs across histories")
        return record(self, rgb, item["visible"])
