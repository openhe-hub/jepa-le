"""V-JEPA 2.1 ViT-G/16. Keep its identity distinct from ViT-g/16.

The same frozen target encoder supports single-frame RoboJEPA rollouts and
the V-JEPA speed protocol. The latter additionally uses the online encoder
and the masked video predictor. No distillation head is substituted.
"""

import os
from pathlib import Path
import sys

import numpy as np
import torch

from .base import UPSTREAM, WEIGHTS, load
from .fair import BLANK, Scorer
from .speed import COLS, GRAM, ROWS, record
from .prepare import REGISTRY, require


KEY = "vj21_2b"


def read_state(root):
    spec = REGISTRY[KEY]
    path = root / KEY / spec["file"]
    require(path, spec["sha256"], spec["bytes"])
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def networks():
    base = Path(os.environ.get("JLE_VJEPA_SOURCE", WEIGHTS / "upstream" / ("vjepa2-" + UPSTREAM)))
    if base.name != "vjepa2-" + UPSTREAM or not base.is_dir():
        raise ValueError("Require the pinned V-JEPA 2 source revision")
    sys.path.insert(0, str(base))
    try:
        from src.hub import backbones
        if not Path(backbones.__file__).resolve().is_relative_to(base.resolve()):
            raise ImportError("V-JEPA package collision")
        return backbones.vjepa2_1_vit_gigantic_384(pretrained=False)
    finally:
        sys.path.pop(0)


def restore(net, state):
    return load(net, {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()})


def load_encoder(root):
    state = read_state(root)
    target, predictor = networks()
    del predictor
    if target.embed_dim != 1664:
        raise ValueError("Expected 1664-wide public target encoder")
    return restore(target, state["target_encoder"])


class GiantAdapter:
    grid, size, width = 24, 384, 1664

    def __init__(self, root):
        from copy import deepcopy
        state = read_state(root)
        online, head = networks()
        if online.embed_dim != self.width:
            raise ValueError("Unexpected encoder width")
        self.target = restore(deepcopy(online), state["target_encoder"])
        self.model = restore(online, state["encoder"])
        self.predictor = restore(head, state["predictor"])

    @staticmethod
    def encode(frames, net, indices):
        # The upstream flag returns the four dense supervision layers.
        # Models remain in eval mode with all gradients disabled.
        return net(frames.transpose(1, 2), indices, training=True)


class GiantScorer(Scorer):
    def __init__(self, root):
        self.a = GiantAdapter(root)
        self.n = self.a.grid**2
        self.info = dict(
            key=KEY, **REGISTRY[KEY], source=UPSTREAM, parameters=sum(p.numel() for p in self.a.model.parameters()),
            grid=24, size=384, width=1664, task_family="masked_latent_completion",
        )
        self.metadata = dict(
            rows=ROWS, cols=COLS, gram_names=GRAM, blank=list(BLANK),
            primary="cos", score_frames=4, history_frames=8, mask_index=0,
        )
        with torch.inference_mode():
            self.blank = self.predict(np.full((1, 8, 256, 256, 3), BLANK, dtype=np.uint8))

    def record(self, item):
        if not np.array_equal(item["rgb"][:, 7], item["rgb"][:, 15]):
            raise ValueError("Different last frames")
        return record(self, item["rgb"], item["visible"])
