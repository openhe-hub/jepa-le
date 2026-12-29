"""Use the released LeWAM dynamics branch with supplied actions. No policy call."""

import importlib
import json
import sys
from types import ModuleType

import torch

from .base import DEVICE, sha
from .branches import BLOCK, normalize_images, standardize
from .source import SOURCES, checked


CONFIGS = {
    "lewam_pt": "ce62d0964ec1a44ce8b0c5d6438e33f3e9c91c5050cc9595ea91d75a864e7efc",
    "lewam_rooms": "64290d18996e1ef08bba0814169bfa4055092d3fdd7be853e3cc78f34dca529f",
}


def no_vit(*args, **kwargs):
    raise ValueError("Only the two ResNet18 releases are supported")


def build_net(root, cfg):
    if (cfg["encoder_backbone"] != "resnet18dp" or cfg["state_head"] != "mse"
            or cfg["history_len"] != 2 or cfg["history_stride"] != BLOCK or cfg["fs"] != BLOCK
            or cfg["img_size"] != 224 or cfg["num_states_pred"] != 1 or cfg["num_views"] != 1):
        raise ValueError("Unexpected LeWAM release")
    folder = checked(root, "lewam")
    namespaces = {"lewam", "stable_pretraining"}
    previous = {n: v for n, v in sys.modules.items() if n.partition(".")[0] in namespaces}
    for name in previous:
        del sys.modules[name]
    try:
        package = ModuleType("lewam")
        package.__path__ = [str(folder / "lewam")]
        sys.modules["lewam"] = package
        # The upstream encoders module imports its unused ViT training backend
        # unconditionally. Refuse that branch without installing the trainer.
        for name in ("stable_pretraining", "stable_pretraining.backbone", "stable_pretraining.backbone.utils"):
            pkg = ModuleType(name)
            pkg.__path__ = []
            sys.modules[name] = pkg
        sys.modules["stable_pretraining.backbone.utils"].vit_hf = no_vit
        model = importlib.import_module("lewam.models.lewam")
        return model.build_model(dict(**cfg, action_dim=cfg["fs"] * cfg["action_raw_dim"]))
    finally:
        for name in list(sys.modules):
            if name.partition(".")[0] in namespaces:
                del sys.modules[name]
        sys.modules.update(previous)


class LeWAM:
    def __init__(self, folder, info):
        config = folder / "lewam_config.json"
        if sha(config) != CONFIGS[info["key"]]:
            raise ValueError("Incorrect LeWAM configuration digest")
        cfg = json.loads(config.read_text())
        self.net = build_net(folder.parent, cfg)
        weights = torch.load(folder / info["file"], weights_only=True, map_location="cpu")
        self.net.load_state_dict(weights, strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.stats = {k: cfg[k] for k in ("action_mean", "action_std")}
        self.info = dict(
            **info, component="dynamics only", source_revision=SOURCES["lewam"]["revision"],
            parameters=sum(t.numel() for t in self.net.parameters()), proprio=False, context_blocks=2,
            image_norm="ImageNet", input_size=224, center_crop=202, stats=self.stats,
        )

    def encode(self, frame, proprio):
        return {"visual": self.net.encode(normalize_images(frame))}

    def predict(self, start, actions):
        if actions.ndim != 3 or actions.size(1) % BLOCK or actions.size(2) != 2:
            raise ValueError("Actions must be complete blocks of five relative controls")
        z = start["visual"]
        if z.shape != (len(actions), 192):
            raise ValueError("Expected one initial state for each sequence")
        # Initial observation has no older frame. Follow LeWAMPolicy: zero
        # on the left, with the corresponding key marked as padding.
        context = torch.stack((torch.zeros_like(z), z), 1)
        pad = torch.tensor([True, False], device=z.device).expand(len(actions), 2)
        states = []
        for block in standardize(actions, self.stats, "action").split(BLOCK, dim=1):
            pred = self.net.predict_states(context, pad, block)
            states.append(pred[:, 0])
            context = torch.cat([context[:, 1:], pred], dim=1)
            pad = torch.zeros_like(pad)
        return {"visual": torch.stack(states, 1)}
