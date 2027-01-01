"""V-JEPA 2.1 g built at 256 pixels, the size of the stored frames. Checkpoint and scoring are those of `v21g`.

The model has no learned positions, so no weight is interpolated. The encoder rescales its rotary
coordinates to 0..15 at every input size. The predictor does not: it sees 0..23 at 384 pixels and 0..15 here.
"""
from copy import deepcopy
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .base import MODELS, SHA256, UPSTREAM, WEIGHTS, Adapter, load, sha
from .fair import BLANK, Scorer

KEY, BASE, SIZE = "v21g_256", "v21g", 256
LAYOUT = dict(encoder_grid=16, encoder_rescaled_rope=True, encoder_rope_reference=16,
              predictor_grid=16, predictor_rescaled_rope=False, learned_positions=[])


class LowAdapter(Adapter):
    def __init__(self):
        fn, filename, _ = MODELS[BASE]
        # Adapter.encode selects the four-level output by this name.
        self.key, self.native, self.size, self.grid = BASE, True, SIZE, SIZE // 16
        self.path = Path(os.environ.get("JLE_WEIGHT_" + BASE.upper(), WEIGHTS / filename))
        state = torch.load(self.path, weights_only=True, map_location="cpu", mmap=True)
        sys.path.insert(0, str(os.environ.get("JLE_VJEPA_SOURCE", WEIGHTS / "upstream" / ("vjepa2-" + UPSTREAM))))
        from src.hub import backbones
        make = backbones._make_vjepa2_1_model
        seen = {}

        def smaller(**kw):
            seen.update(kw)
            return make(**{**kw, "img_size": SIZE})

        backbones._make_vjepa2_1_model = smaller
        try:
            enc, pred = getattr(backbones, fn)(pretrained=False)
        finally:
            backbones._make_vjepa2_1_model = make
        if seen["img_size"] != 384 or seen["model_name"] != fn:
            raise ValueError("Upstream constructor changed")
        a, b = enc.blocks[0].attn, pred.predictor_blocks[0].attn
        self.width = enc.embed_dim
        layout = dict(encoder_grid=a.grid_size, encoder_rescaled_rope=a.interpolate_rope,
                      encoder_rope_reference=a.pretrained_grid_size, predictor_grid=b.grid_size,
                      predictor_rescaled_rope=b.interpolate_rope,
                      learned_positions=[k for net in (enc, pred) for k in net.state_dict() if "pos_embed" in k])
        if layout != LAYOUT:
            raise ValueError(layout)

        def weights(name):
            return {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state[name].items()}

        self.target = load(deepcopy(enc), weights("target_encoder"))
        self.predictor = load(pred, weights("predictor"))
        self.model = load(enc, weights("encoder"))
        self.info = dict(key=KEY, base_key=BASE, file=self.path.name, sha256=sha(self.path), size=SIZE,
                         grid=self.grid, width=self.width, native=True, source=UPSTREAM, layout=layout,
                         trainable=0, parameters=sum(p.numel() for p in self.model.parameters()))
        if self.info["sha256"] != SHA256[BASE]["sha256"]:
            raise ValueError(f"Not the evaluated checkpoint: {self.path.name}")


class LowScorer(Scorer):
    def __init__(self):
        self.a = LowAdapter()
        self.n = self.a.grid**2
        with torch.inference_mode():
            self.blank = self.predict(np.full((1, 8, 256, 256, 3), BLANK, dtype=np.uint8))
