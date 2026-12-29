"""VideoMAE masked suffix completion. Targets are normalized pixel tubelets.

Only the eight historical frames are visible. The model expects 16 frames.
The final eight slots are hidden, and only the first four hidden frames are scored.
Targets are computed after prediction. The two future candidates are fixed across
histories. There is no context-conditioned target encoder in this model.
"""

import numpy as np
import torch
from torch.nn import functional as F

from .base import DEVICE, mask_for, tensorize
from .fair import BLANK


def labels(x, patch=16, tubelet=2):
    """Match Transformers 4.57.6 VideoMAEForPreTraining norm_pix_loss exactly."""
    b, t, c, h, w = x.shape
    if c != 3 or t % tubelet or h % patch or w % patch:
        raise ValueError("Incomplete tubelets")
    std = x.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
    rgb = (x * std + mean).reshape(b, t // tubelet, tubelet, c, h // patch, patch, w // patch, patch)
    z = rgb.permute(0, 1, 4, 6, 2, 5, 7, 3).reshape(b, -1, tubelet * patch**2, c)
    z = (z - z.mean(dim=-2, keepdim=True)) / (z.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6)
    return z.flatten(-2)


def complete(model, history, output_frames=4):
    cfg = model.config
    b, frames, c, h, w = history.shape
    q, p = cfg.tubelet_size, cfg.patch_size
    if (frames % q or output_frames % q or cfg.num_frames % q or frames + output_frames > cfg.num_frames
            or h != w or h != cfg.image_size or h % p):
        raise ValueError("Invalid mask shape")
    n = (h // p)**2
    masked = torch.arange(cfg.num_frames // q * n, device=history.device) >= frames // q * n
    pad = history.new_zeros(b, cfg.num_frames - frames, c, h, w)
    result = model(pixel_values=torch.cat((history, pad), dim=1), bool_masked_pos=masked.expand(b, -1))
    pred = result.logits[:, :output_frames // q * n]
    if pred.shape != (b, output_frames // q * n, c * q * p**2):
        raise ValueError(f"Unexpected MAE prediction {pred.shape}")
    return pred


def matrices(rows, targets, keep):
    if not keep.any():
        raise ValueError("No valid patches")
    x, y = rows[:, keep].double(), targets[:, keep].double()
    out = {}
    for k, arr in (
        ("mse", torch.stack([(x - t).square().mean((1, 2)) for t in y], 1)),
        ("cos", torch.einsum("ind,jnd->ij", F.normalize(x, dim=-1), F.normalize(y, dim=-1)) / x.size(1)),
    ):
        out[k] = arr.cpu().tolist()
    z = torch.cat((x, y)).flatten(1)
    out["gram"] = ((z @ z.T) / z.size(1)).cpu().tolist()
    return out


class PixelScorer:
    def __init__(self, folder, info):
        from transformers import VideoMAEForPreTraining
        model, load = VideoMAEForPreTraining.from_pretrained(
            str(folder), local_files_only=True, use_safetensors=True, output_loading_info=True
        )
        if any(load[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete model: {load}")
        cfg = model.config
        if (cfg.image_size, cfg.num_frames, cfg.patch_size, cfg.tubelet_size, cfg.norm_pix_loss) != (224, 16, 16, 2, True):
            raise ValueError("Wrong pretraining objective")
        self.model = model.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(**info, parameters=model.num_parameters(), task_family="masked_pixel_reconstruction")
        rows = ["pred_slow", "pred_fast", "still", "blank", "hold_slow", "hold_fast"]
        cols = ["future_slow", "future_fast"]
        self.metadata = dict(
            rows=rows, cols=cols, gram_names=rows + cols, blank=list(BLANK), primary="mse",
            target_space="per-channel normalized RGB tubelets", history_frames=8, score_frames=4,
            masked_frames=8, candidate_path="future_only",
        )

    def record(self, item):
        rgb = item["rgb"]
        if rgb.dtype != np.uint8 or rgb.shape != (2, 24, 256, 256, 3):
            raise ValueError("Expected two eight-frame speed histories and two four-frame candidates per anchor")
        if not np.array_equal(rgb[:, 7], rgb[:, 15]):
            raise ValueError("Last frame differs across histories")
        keep = mask_for(item["visible"], 14).repeat(2)
        out = {"mse": [], "cos": [], "gram": []}
        for frames in rgb:
            histories = np.stack((
                frames[:8], frames[8:16], np.repeat(frames[7:8], 8, axis=0),
                np.full_like(frames[:8], BLANK),
            ))
            x = tensorize(histories, 224)
            predicted = complete(self.model, x)
            copied = labels(x[:2, -2:].repeat(1, 2, 1, 1, 1))
            y = labels(tensorize(np.stack((frames[16:20], frames[20:24])), 224))
            per = matrices(torch.cat((predicted, copied)), y, keep)
            for key, value in per.items():
                out[key].append(value)
        return out
