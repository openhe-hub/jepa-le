"""V-JEPA 2, V-JEPA 2.1 and DINOv2 adapters. Weights and upstream source are read from local folders."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

UPSTREAM = "204698b45b3712590f06245fbfba32d3be539812"
DEVICE = os.environ.get("JLE_DEVICE", "cuda")
WEIGHTS = Path(os.environ.get("JLE_WEIGHTS", "weights"))
SHA256 = json.loads(Path(__file__).with_name("base_weights.json").read_text())
MODELS = {
    "v2l": ("vjepa2_vit_large", "vitl.pt", 256),
    "v2g": ("vjepa2_vit_giant", "vitg.pt", 256),
    "v21b": ("vjepa2_1_vit_base_384", "vjepa2_1_vitb_dist_vitG_384.pt", 384),
    "v21l": ("vjepa2_1_vit_large_384", "vjepa2_1_vitl_dist_vitG_384.pt", 384),
    "v21g": ("vjepa2_1_vit_giant_384", "vjepa2_1_vitg_384.pt", 384),
    "dino": (
        "dinov2_vitl14",
        "dinov2_vitl14_pretrain.pth",
        224,
    ),
}


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def load(net, weights):
    net.load_state_dict(weights, strict=True, assign=True)
    return net.eval().requires_grad_(False).to(DEVICE)


def tensorize(rgb, size):
    x = torch.from_numpy(rgb).to(DEVICE).float().permute(0, 1, 4, 2, 3).contiguous().div_(255.0)
    b, t = x.shape[:2]
    if x.shape[-1] != size:
        x = F.interpolate(
            x.flatten(0, 1), size=(size, size), mode="bilinear", align_corners=False, antialias=True
        ).reshape(b, t, 3, size, size)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    return (x - mean) / std


def mask_for(visible, grid):
    return (
        F.interpolate(
            torch.from_numpy(visible).float().to(DEVICE)[None, None], size=(grid, grid), mode="area"
        )[0, 0].flatten()
        >= 0.5
    )


def indices(b, a, c, n):
    return torch.arange(a * n, c * n, device=DEVICE).repeat(b, 1)


class Adapter:
    def __init__(self, key):
        self.key = key
        fn, filename, self.size = MODELS[key]
        p = Path(os.environ.get("JLE_WEIGHT_" + key.upper(), WEIGHTS / filename))
        self.path = p
        self.native = key in ("v2l", "v2g", "v21g")
        self.grid = self.size // (14 if key == "dino" else 16)
        self.width = None
        state = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
        if key == "dino":
            import timm

            net = timm.create_model(
                "vit_large_patch14_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                dynamic_img_size=True,
            )
            # timm has no masked patch input at inference.
            state.pop("mask_token")
            self.model = load(net, state)
            self.width = net.embed_dim
        else:
            sys.path.insert(
                0, str(os.environ.get("JLE_VJEPA_SOURCE", WEIGHTS / "upstream" / ("vjepa2-" + UPSTREAM)))
            )
            from src.hub import backbones

            enc, pred = getattr(backbones, fn)(pretrained=False)
            self.width = enc.embed_dim

            def weights(name):
                return {
                    k.removeprefix("module.").removeprefix("backbone."): v
                    for k, v in state[name].items()
                }

            if self.native:
                self.target = load(deepcopy(enc), weights("target_encoder"))
                self.predictor = load(pred, weights("predictor"))
                self.model = load(enc, weights("encoder"))
            else:
                # B/L distillation heads predict teacher features. Do not compare to student targets.
                self.model = load(enc, weights("ema_encoder"))
        self.info = dict(
            key=key,
            file=p.name,
            sha256=sha(p),
            size=self.size,
            width=self.width,
            native=self.native,
            trainable=sum(x.numel() for x in self.model.parameters() if x.requires_grad),
            parameters=sum(x.numel() for x in self.model.parameters()),
            grid=self.grid,
        )
        if key.startswith("v2"):
            self.info["source"] = UPSTREAM
        if self.info["sha256"] != SHA256[key]["sha256"]:
            raise ValueError(f"Not the evaluated checkpoint: {p.name}")
        assert self.info["trainable"] == 0

    def encode(self, x, model, ix):
        x = x.transpose(1, 2)
        if self.key == "v21g":
            return model(
                x, ix, training=True
            )  # request four output layers, network remains in eval()
        return model(x, ix)
