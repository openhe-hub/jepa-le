"""Matched ViT-B/16 inference for the independent OK-AI ImageNet-1K runs.

The release trains a separate norm_patch only for iBOT. Use it on the
patch output instead of silently falling back to the CLS normalization.
"""
from functools import partial
import json

from safetensors.torch import load_file
from torch import nn

from .prepare import require


KEYS = ("ok_lejepa", "ok_dino", "ok_ibot")


def backbone():
    from timm.models.vision_transformer import VisionTransformer
    net = VisionTransformer(
        img_size=224, patch_size=16, in_chans=3, num_classes=0, embed_dim=768,
        depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True, init_values=None,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
    # Match the reference's plain PyTorch fallback: scale Q before matmul.
    for block in net.blocks:
        block.attn.fused_attn = False
    return net


def patch_state(net, state, ibot):
    keys = set(net.state_dict())
    trunk = {}
    skipped = []
    for name, tensor in state.items():
        if not name.startswith("backbone."):
            raise ValueError(f"Unexpected non-backbone tensor {name}")
        name = name.removeprefix("backbone.")
        if ibot and name in ("norm.weight", "norm.bias"):
            # Only CLS uses the final "norm" when patchwise normalization
            # was trained. CLS is discarded after the last attention block.
            skipped.append(name)
        elif ibot and name in ("norm_patch.weight", "norm_patch.bias"):
            trunk[name.replace("norm_patch.", "norm.")] = tensor
        elif name in keys:
            trunk[name] = tensor
        elif name.startswith("cva_module_proj.") or (ibot and name == "mask_token"):
            skipped.append(name)
        else:
            raise ValueError(f"Unexpected non-trunk tensor {name}")
    net.load_state_dict(trunk, strict=True)
    return net, sorted(skipped)


def restore(folder):
    require(folder / "config.json", "5e3ff052e10f953e754d69bbd361a65f83a7ac99db956e65e5d37905235120be")
    require(folder / "preprocessor_config.json", "b80c65122baf0c280beb8e3f48e52447f60be990411122fda205e779191b4738")
    cfg = json.loads((folder / "config.json").read_text())
    if (cfg["depth"], cfg["embed_dim"], cfg["num_heads"], cfg["image_size"], cfg["patch_size"]) != (12, 768, 12, 224, 16):
        raise ValueError("Incompatible OK-AI ViT")
    return patch_state(backbone(), load_file(str(folder / "model.safetensors")), folder.name == "ok_ibot")
