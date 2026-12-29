"""Single-view distances using I-JEPA and LeVJEPA 1.5.

No temporal forecasting claim. A repeated input for LeVJEPA follows its
image evaluation recipe. Average repeated-frame patch features, omit CLS.
"""

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from .base import DEVICE, mask_for, tensorize
from .pairs import KINDS, matrices
from .source import SOURCES, upstream
from . import matched


def frames(images):
    if images.dtype != np.uint8 or images.ndim not in (4, 5) or images.shape[-3:] != (256, 256, 3):
        raise ValueError("Expected an RGB stack (one image at a time)")
    if images.ndim == 5 and images.shape[:2] != (2, 16):
        raise ValueError("Unexpected trajectory dimensions")
    return images.reshape(-1, 256, 256, 3)


def load_levjepa(root, path):
    source_key = "LeVJEPA-1.5-Large"
    with upstream(root, source_key) as source:
        mod = source("modeling_levjepa.py")
        cfg = mod.LeVJEPAConfig.from_json_file(str(path / "config.json"))
        if cfg.attn_mode != "block_causal" or cfg.num_frames != 16 or cfg.tubelet_size != 1:
            raise ValueError("Unexpected LeVJEPA configuration")
        net = mod.LeVJEPAModel(cfg)
        net.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return net


class GoalScorer:
    def __init__(self, folder, info):
        self.lev = info["key"] == "levjepa_l"
        self.matched = info["key"] in matched.KEYS
        if self.matched:
            net, skipped = matched.restore(folder)
            info = dict(**info, ignored_pretraining_tensors=skipped, epochs=300, architecture="ViT-B/16")
            self.grid = 14
        elif self.lev:
            net = load_levjepa(folder.parent, folder)
            self.grid = 14
            info = dict(**info, source_revision=SOURCES["LeVJEPA-1.5-Large"]["revision"])
        else:
            from transformers import IJepaModel
            net, missing = IJepaModel.from_pretrained(
                str(folder), local_files_only=True, use_safetensors=True, output_loading_info=True,
            )
            if any(missing[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError(f"Incomplete I-JEPA load: {missing}")
            self.grid = 16
        self.model = net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, parameters=sum(p.numel() for p in net.parameters()), size=224,
            image_norm="ImageNet" if self.lev or self.matched else "0.5/0.5",
            repetitions=16 if self.lev else 1, grid=self.grid, task_family="frozen_patch_encoder",
        )
        self.metadata = dict(
            kinds=list(KINDS), encoder="ema" if self.lev else "image", primary="l2",
            pooling="mean across repeated frames before token-wise layer norm" if self.lev else "none",
        )

    def encode(self, rgb):
        if self.matched:
            x = tensorize(rgb[:, None], 224)[:, 0]
            z = self.model.forward_features(x)[:, 1:]
        elif self.lev:
            x = tensorize(rgb[:, None], 224).transpose(1, 2).repeat(1, 1, 16, 1, 1)
            z = self.model(pixel_values=x).last_hidden_state[:, 1:]
            z = z.reshape(len(rgb), 16, 196, -1).mean(1)
        else:
            x = torch.from_numpy(rgb).to(DEVICE).float().permute(0, 3, 1, 2)
            x = F.interpolate(x, (224, 224), mode="bilinear", antialias=True, align_corners=False)
            z = self.model(pixel_values=x / 127.5 - 1).last_hidden_state
        if z.shape[:2] != (len(rgb), self.grid**2):
            raise ValueError("Unexpected patch count")
        return F.layer_norm(z.float(), (z.size(-1),))

    def record(self, item):
        rgb = frames(item["rgb"])
        visible = item["visible"]
        if visible.ndim > 2:
            visible = visible.reshape(-1, *visible.shape[-2:])
            if not np.all(visible == visible[0]):
                raise ValueError("Cannot compare unaligned crop masks")
            visible = visible[0]
        valid = mask_for(visible, self.grid)
        if not valid.any():
            raise ValueError("No visible patches")
        batch = 2 if self.lev else 8
        features = [
            self.encode(np.ascontiguousarray(rgb[i:i+batch]))[:, valid]
            for i in range(0, len(rgb), batch)
        ]
        z = torch.cat(features)
        return dict(tokens=z.shape[1], **matrices(z))
