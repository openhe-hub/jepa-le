"""Pinned DINOv2 encoders with the official per-variant positional interpolation."""
from .source import SOURCES, upstream

SMALL = dict(
    key="dinov2_official", file="dinov2_vits14_pretrain.pth",
    url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    bytes=88283115, sha256="b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    license="apache-2.0", source_revision=SOURCES["dinov2"]["revision"],
    pos_interpolate_offset=0.1, pos_interpolate_antialias=False,
)


def dinov2(root, registers=False):
    """Reproduce facebookresearch/dinov2 hub backbones without fetching code in a job."""
    with upstream(root, "dinov2") as source:
        mod = source("dinov2/models/vision_transformer.py")
        make = mod.vit_base if registers else mod.vit_small
        return make(
            img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp", block_chunks=0,
            num_register_tokens=4 if registers else 0,
            interpolate_antialias=registers, interpolate_offset=0.0 if registers else 0.1,
        )
