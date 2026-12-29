"""Task-specific TwoRoom adapters using the same interface as the LeWM baseline."""

import hashlib
import io
import json
import tarfile

import torch

from .base import DEVICE
from .compact import Compact, make_intact, make_salt, vi_t_compat
from .prepare import REGISTRY
from .registry import checked_weights
from .source import SOURCES


def room_weights(root, key):
    if key == "salt_rooms":
        folder, info = checked_weights(root, key)
        cfg = json.loads((folder / "config.json").read_text())
        if (cfg["action_encoder"]["input_dim"], cfg["predictor"]["num_modes"], cfg["encoder"]["image_size"]) != (10, 16, 224):
            raise ValueError("Unexpected SALT geometry")
        state = torch.load(folder / info["file"], weights_only=True, map_location="cpu")
        return state, info
    if key != "intact_rooms":
        raise ValueError(f"Unknown TwoRoom model {key}")
    spec = REGISTRY[key]
    folder, release = checked_weights(root, spec["archive_key"])
    with tarfile.open(folder / release["file"], "r|gz") as archive:
        for member in archive:
            if member.name == spec["archive_member"] and member.isfile() and member.size == spec["bytes"]:
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
                    raise ValueError("Incorrect TwoRoom release")
                state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
                return state, dict(key=key, **spec, archive_sha256=release["sha256"])
    raise ValueError("Missing INTACT TwoRoom member")


class RoomForward(Compact):
    def __init__(self, key, root, stats):
        if stats["count"] != 910809 or stats["ddof"] != 0 or stats["training_hash"] != (
            "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"
        ):
            raise ValueError("Unexpected TwoRoom action statistics")
        self.stats, self.hierarchical = stats, False
        state, info = room_weights(root, key)
        salt = key == "salt_rooms"
        self.net = make_salt(root) if salt else make_intact(root)
        self.net.load_state_dict(vi_t_compat(state), strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, stats=stats, source_revision=SOURCES["SALT" if salt else "INTACT-JEPA"]["revision"],
            context_blocks=1 if salt else 3, image_norm="ImageNet",
            component="state-affine transition" if salt else "forward head only, E1, seed 3072",
            parameters=sum(p.numel() for p in self.net.parameters()),
        )


def make_extra(key):
    from .rooms import WEIGHTS, STATS
    if key == "l2wm_rooms":
        from .lowrank import LowRank
        return LowRank(*checked_weights(WEIGHTS, key))
    if key in ("epi_rooms", "flexi_rooms"):
        from .chunked import EpiWM, FlexiWorld
        cls = EpiWM if key == "epi_rooms" else FlexiWorld
        return cls(*checked_weights(WEIGHTS, key))
    if key == "lewam_rooms":
        from .lewam import LeWAM
        return LeWAM(*checked_weights(WEIGHTS, key))
    return RoomForward(key, WEIGHTS, STATS)
