"""DINO-Foresight, a Cityscapes next-frame feature predictor.

Use the four latest observed frames. Report the native next frame and the
autoregressive four-frame rollout separately. The official checkpoint already
contains DINOv2, the PCA basis and the normalization statistics.
"""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import DEVICE
from .fair import BLANK
from .dino import dinov2
from .source import SOURCES, upstream
from .videomae import matrices


class Predictor(nn.Module):
    def __init__(self, root):
        super().__init__()
        self.dino_v2 = dinov2(root, registers=True)
        with upstream(root, "DINO-Foresight") as source:
            mask = source("src/attention_masked.py").MaskTransformer
            self.maskvit = mask(
                shape=(5, 16, 32), embedding_dim=1152, hidden_dim=1152, depth=12, heads=8,
                mlp_dim=4608, dropout=0.1, use_fc_bias=True, seperable_attention=True,
                seperable_window_size=1, use_first_last=False,
            )
        self.maskvit.fc_in = nn.Identity()
        self.embed = nn.Linear(1152, 1152)
        self.replace_vector = nn.Parameter(torch.zeros(1, 1, 1, 1, 1152))
        self.register_buffer("pca_mean", torch.empty(3072))
        self.register_buffer("pca_components", torch.empty(1152, 3072))
        self.register_buffer("mean", torch.empty(3072))
        self.register_buffer("std", torch.empty(3072))

    def encode(self, rgb):
        if rgb.dtype != np.uint8 or rgb.shape[1:] != (256, 256, 3):
            raise ValueError("Bad DINO-Foresight RGB stack")
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(DEVICE).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, (224, 448), mode="bilinear", antialias=True, align_corners=False)
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        y = self.dino_v2.get_intermediate_layers(x, n=[2, 5, 8, 11], norm=True)
        z = (torch.cat(y, -1) - self.mean) / self.std
        return ((z - self.pca_mean) @ self.pca_components.T).reshape(len(x), 16, 32, 1152)

    def next(self, history):
        if history.shape[1:] != (4, 16, 32, 1152):
            raise ValueError("Expected four VFM feature grids")
        embed = self.embed(history)
        mask = self.replace_vector.expand(len(history), 1, 16, 32, 1152)
        result, = self.maskvit(torch.cat((embed, mask), 1))
        return result[:, -512:].reshape(len(history), 16, 32, 1152)


def rollout(predictor, history, count=4):
    states = []
    for _ in range(count):
        z = predictor.next(history)
        states.append(z)
        history = torch.cat((history[:, 1:], z[:, None]), 1)
    return torch.stack(states, 1)


def score(features, candidates, valid):
    steps = features.size(1)
    keep = valid.repeat(steps)
    rows = features.flatten(1, 3)
    cols = candidates.flatten(1, 3)
    out = matrices(rows, cols, keep)
    x, y = rows[:, keep].double(), cols[:, keep].double()
    costs = [F.smooth_l1_loss(x, t.expand_as(x), reduction="none", beta=0.1).mean((1, 2)) for t in y]
    out["smooth_l1"] = torch.stack(costs, 1).cpu().tolist()
    return out


class ForesightScorer:
    def __init__(self, folder, info):
        # The Lightning training metadata includes an argparse.Namespace. Never
        # import Lightning, instantiate a remote training class, or load a pickle PCA.
        with torch.serialization.safe_globals([argparse.Namespace]):
            raw = torch.load(folder / info["file"], weights_only=True, map_location="cpu", mmap=True)
        cfg = raw["hyper_parameters"]["args"]
        if (cfg.sequence_length != 5 or cfg.masking != "simple_replace" or cfg.hidden_dim != 1152
                or cfg.loss_type != "SmoothL1" or cfg.beta_smoothl1 != 0.1
                or not cfg.seperable_attention or cfg.heads != 8 or cfg.layers != 12
                or cfg.output_activation != "none" or cfg.dinov2_variant != "vitb14_reg"
                or list(cfg.d_layers) != [2, 5, 8, 11] or list(cfg.img_size) != [224, 448]):
            raise ValueError("Incompatible DINO-Foresight release")
        self.net = Predictor(folder.parent)
        self.net.load_state_dict(raw["state_dict"], strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, parameters=sum(p.numel() for p in self.net.parameters()), size=[224, 448],
            task_family="autoregressive_DINOv2_features", training_domain="Cityscapes",
            source_revision=SOURCES["DINO-Foresight"]["revision"],
            dinov2_revision=SOURCES["dinov2"]["revision"],
        )
        rows = ["pred_slow", "pred_fast", "still", "blank", "hold_slow", "hold_fast"]
        cols = ["future_slow", "future_fast"]
        self.metadata = dict(
            rows=rows, cols=cols, gram_names=rows + cols, blank=list(BLANK), primary="smooth_l1",
            target_space="DINOv2-B/14 register, layers 2/5/8/11, frozen 1152-d PCA",
            history_frames=4, score_frames=4, native_frames=1, candidate_path="future_only",
            rollout="four one-step forecasts, left shift and append each prediction",
        )
        with torch.inference_mode():
            blank = self.net.encode(np.full((1, 256, 256, 3), BLANK, dtype=np.uint8))
            self.blank = rollout(self.net, blank[None].expand(1, 4, -1, -1, -1))

    def record(self, item):
        rgb = item["rgb"]
        if rgb.dtype != np.uint8 or rgb.shape != (2, 24, 256, 256, 3):
            raise ValueError("Bad speed input")
        if not np.array_equal(rgb[:, 7], rgb[:, 15]):
            raise ValueError("Speed histories must end on the same frame")
        mask = torch.from_numpy(item["visible"]).to(DEVICE).float()[None, None]
        valid = F.interpolate(mask, (16, 32), mode="area").flatten() >= 0.5
        outputs = {}
        for x in rgb:
            past = self.net.encode(x[[4, 5, 6, 7, 12, 13, 14, 15]]).reshape(2, 4, 16, 32, 1152)
            still = past[:1, -1:].expand(-1, 4, -1, -1, -1)
            pred = rollout(self.net, torch.cat((past, still)))
            rows = torch.cat((pred, self.blank, past[:, -2:].repeat(1, 2, 1, 1, 1)))
            targets = self.net.encode(x[16:]).reshape(2, 4, 16, 32, 1152)
            for prefix, steps in [("", 4), ("next_", 1)]:
                for key, values in score(rows[:, :steps], targets[:, :steps], valid).items():
                    outputs.setdefault(prefix + key, []).append(values)
        return outputs
