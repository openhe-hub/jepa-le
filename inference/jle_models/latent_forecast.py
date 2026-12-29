"""Latent-Foresight on the same frame subset as DINO-Foresight.

Use the official low-resolution Cityscapes release and its one-step Euler
evaluation. Compare decoded normalized DINOv2 features with actual candidates.
All random draws are paired across histories before scoring.
"""

import argparse
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import DEVICE
from .fair import BLANK
from .dfot import SEEDS, seed_for
from .dino import dinov2
from .source import SOURCES, upstream


def build_head(root, cfg):
    before = list(sys.path)
    sys.path.insert(0, str(root / "dfot_libs"))
    try:
        with upstream(root, "Latent-Foresight") as source:
            ae = source("src/modules/autoencoders.py").TransformerAE(
                feat_dim=3072, layers=cfg.ae_layers, heads=cfg.ae_attn_heads, hidden_dim=cfg.ae_hidden_dim,
                bottleneck_dim=cfg.bottleneck_dim, feature_size=(16, 32), model_gaussian=False,
                assymetric=False, norm_type=cfg.ae_norm_type, use_inv_bn=cfg.use_inv_bn, use_rope=cfg.use_rope,
            )
            predictor = source("src/modules/dit.py").MaskTransformer(
                shape=(5, 16, 32), embedding_dim=cfg.bottleneck_dim, hidden_dim=cfg.hidden_dim, depth=cfg.layers,
                heads=cfg.heads, mlp_dim=4*cfg.hidden_dim, dropout=cfg.dropout, use_fc_bias=cfg.use_fc_bias,
                seperable_attention=True, seperable_window_size=cfg.seperable_window_size,
                use_first_last=cfg.use_first_last,
            )
            predictor.fc_in = nn.Identity()
    finally:
        sys.path[:] = before
    return ae, predictor


class LatentPredictor(nn.Module):
    def __init__(self, root, cfg):
        super().__init__()
        self.dino_v2 = dinov2(root, registers=True)
        self.ae, self.maskvit = build_head(root, cfg)
        self.embed = nn.Linear(cfg.bottleneck_dim, cfg.hidden_dim)
        self.register_buffer("mean_f", torch.empty(3072))
        self.register_buffer("std_f", torch.empty(3072))

    def normalized(self, rgb):
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(DEVICE).float().permute(0, 3, 1, 2) / 255
        x = F.interpolate(x, (224, 448), mode="bilinear", antialias=True, align_corners=False)
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        h = torch.cat(self.dino_v2.get_intermediate_layers(x, n=[2, 5, 8, 11], norm=True), dim=-1)
        return (h - self.mean_f) / self.std_f

    def forecast(self, x, seeds):
        # Context is four observations. A single Euler interval from 0 to 1
        # returns the clean-feature estimate directly.
        n = len(x)
        z, _ = self.ae.encode(x.flatten(0, 1))
        z = z.reshape(n, 4, 16, 32, 256).repeat(len(seeds), 1, 1, 1, 1)
        rng = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
        out = []
        for _ in range(4):
            noise = torch.stack([torch.randn(1, 16, 32, 256, generator=g) for g in rng]).to(x.device)
            noisy = torch.cat([z, noise.repeat_interleave(n, dim=0)], dim=1)
            t0 = noisy.new_zeros((len(noisy), 1, 1, 1, 1))
            est, = self.maskvit(self.embed(noisy), timestep=t0)
            future = est[:, -512:]
            out.append(self.ae.decode(future).unflatten(0, (len(seeds), n)))
            z = torch.cat([z[:, 1:], future.reshape(len(z), 1, 16, 32, 256)], 1)
        return torch.stack(out, dim=2)


def prediction_costs(rows, targets, keep):
    # Loop over seed to limit memory. Each RMS-like scale is shared by all
    # candidates. The reported cost is a direct mean of squared residuals.
    y = targets[:, :, keep].double().flatten(1)
    costs = []
    for state in rows:
        x = state[:, :, keep].double().flatten(1)
        costs.append(torch.stack([(x - goal).square().mean(-1) for goal in y], -1))
    return torch.stack(costs)


class LatentScorer:
    def __init__(self, folder, info):
        with torch.serialization.safe_globals([argparse.Namespace]):
            raw = torch.load(folder / info["file"], map_location="cpu", mmap=True, weights_only=True)
        cfg = raw["hyper_parameters"]["args"]
        if (cfg.sequence_length != 5 or list(cfg.img_size) != [224, 448] or cfg.model_gaussian
                or cfg.bottleneck_dim != 256 or list(cfg.d_layers) != [2, 5, 8, 11]
                or not cfg.seperable_attention or cfg.dataset != "cityscapes"):
            raise ValueError("Incompatible Latent-Foresight checkpoint")
        self.net = LatentPredictor(folder.parent, cfg)
        self.net.load_state_dict(raw["state_dict"], strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, source_revision=SOURCES["Latent-Foresight"]["revision"],
            dinov2_revision=SOURCES["dinov2"]["revision"], training_domain="Cityscapes",
            task_family="rectified_flow_of_DINOv2_features", size=[224, 448],
        )
        self.metadata = dict(
            rows=["pred_slow", "pred_fast", "still", "blank", "hold_slow", "hold_fast"],
            cols=["future_slow", "future_fast"], seeds=list(SEEDS), blank=list(BLANK), primary="mse",
            history_frames=4, score_frames=4, native_frames=1, candidate_path="future_only",
            sampler="one Euler step per future, four autoregressive targets",
            statistic="Mean of seed-wise costs before paired choices",
            noise="paired within seed across histories, independent by forecast step",
            noise_control="same slow history with seed s versus seed s+1 modulo three",
            target_space="decoded normalized DINOv2-B/14 register features, layers 2/5/8/11",
        )

    def record(self, item):
        rgb = item["rgb"]
        if rgb.dtype != np.uint8 or rgb.shape != (2, 24, 256, 256, 3):
            raise ValueError("Unexpected speed pair")
        if not np.array_equal(rgb[:, 7], rgb[:, 15]):
            raise ValueError("Different last frames")
        mask = torch.from_numpy(item["visible"]).to(DEVICE).float()[None, None]
        keep = F.interpolate(mask, (16, 32), mode="area").flatten() >= 0.5
        if not keep.any():
            raise ValueError("No valid pixels")
        out = {}
        for x in rgb:
            seeds = [seed_for(x[7], seed) for seed in SEEDS]
            frames = np.concatenate([x[[4, 5, 6, 7, 12, 13, 14, 15]], np.full_like(x[:1], BLANK)])
            features = self.net.normalized(frames)
            hist = features[:8].reshape(2, 4, 512, 3072)
            conditions = torch.cat([hist, features[[3, 8]][:, None].expand(-1, 4, -1, -1)])
            pred = self.net.forecast(conditions, seeds)
            hold = hist[:, -2:].repeat(1, 2, 1, 1)[None].expand(len(seeds), -1, -1, -1, -1)
            rows = torch.cat([pred, hold], 1)
            targets = self.net.normalized(x[16:]).reshape(2, 4, 512, 3072)
            out.setdefault("derived_seeds", []).append(seeds)
            for frames_scored, name in [(4, "mse"), (1, "next_mse")]:
                per = prediction_costs(rows[:, :, :frames_scored], targets[:, :frames_scored], keep)
                out.setdefault("per_seed_"+name, []).append(per.cpu().tolist())
                out.setdefault(name, []).append(per.mean(0).cpu().tolist())
        return out
