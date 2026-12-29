"""Recurrent latent update for L²WM. Local academic evaluation, no weights distributed."""

import json
import numpy as np
import torch
from torch import nn

from .base import DEVICE
from .branches import BLOCK, normalize_images, standardize
from .chunked import normalization, source_stats
from .compact import tiny_encoder, vi_t_compat
from .prepare import require
from .source import upstream, SOURCES


CONFIGS = {
    "l2wm_pt": "cea998e5f79d9d07294b0559038be64c57f6cd7349b420c6d7494ad2dff49dc5",
    "l2wm_rooms": "1cbceb070a5947c7c679e9f316ffae66e0ac36210a3842546d107748831f164c",
}


def make(root, spec):
    if (spec["gate_mode"] != "rank" or spec["readout_normalization"] != "none"
            or spec["gate_scaling"] != "factor" or spec["aux_dim"] != 0):
        raise ValueError("Unsupported operator")
    with upstream(root, "l2wm") as source:
        model = source("jepa.py").JEPA
        mlp = source("module.py").MLP
        operator = source("mulo.py").MuLO
        dimensions = ("input_dim", "action_dim", "num_frames", "rank", "heads", "state_hidden_dim", "action_hidden_dim")
        return model(
            tiny_encoder(), operator(**{k: spec[k] for k in dimensions}),
            mlp(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d),
        )


class LowRank:
    def __init__(self, folder, info):
        path = folder / "config.json"
        require(path, CONFIGS[info["key"]])
        cfg = json.loads(path.read_text())
        is_rooms = info["key"].endswith("_rooms")
        if cfg["predictor"]["dataset_name"] != ("tworoom" if is_rooms else "pusht"):
            raise ValueError("Incorrect environment")
        self.stats = normalization(source_stats(folder, is_rooms), sample=False)
        center = -np.asarray(self.stats["action_mean"]) / np.asarray(self.stats["action_std"])
        np.testing.assert_allclose(np.tile(center, BLOCK), cfg["stationary_action"], atol=1e-5, rtol=1e-4)
        self.net = make(folder.parent, cfg["predictor"])
        state = torch.load(folder / info["file"], map_location="cpu", weights_only=True)
        # The upstream evaluator discards a legacy constant not used by this operator.
        state.pop("stationary_action", None)
        self.net.load_state_dict(vi_t_compat(state), strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, parameters=sum(p.numel() for p in self.net.parameters()),
            source_revision=SOURCES["l2wm"]["revision"], context_blocks=3, stats=self.stats,
            component="rank 32, four heads, history-conditioned recurrence", proprio=False, image_norm="ImageNet",
        )

    def encode(self, frame, proprio):
        return {"visual": self.net.encode({"pixels": normalize_images(frame)[:, None]})["emb"][:, 0]}

    def predict(self, start, actions):
        if actions.ndim != 3 or actions.size(1) % BLOCK or actions.size(2) != 2:
            raise ValueError("Expected complete 5-action blocks")
        x = standardize(actions, self.stats, "action").reshape(len(actions), -1, 2 * BLOCK)
        return {"visual": self.net.predictor.rollout_features(start["visual"], x, terminal_only=False)}
