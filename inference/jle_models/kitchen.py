"""RoboJEPA PandaOmron open-loop evaluation on the re-rendered controller ladder.

A model step is four distinct 20 Hz commands packed in the native order.
Camera and proprio conditions match the action-key training regime. Targets
are encoded separately after open-loop prediction and restart at step 40.
"""

import json
import sys
from types import ModuleType

import numpy as np
import torch
from torch.nn import functional as F

from .base import DEVICE
from .prepare import require
from .source import SOURCES, checked, upstream

WEIGHTS = dict(
    key="robojepa22m", file="cooldown_22m_150k.pth.tar", bytes=102192971,
    sha256="bdd77b212d81e11438fd6bd85525bed72ff1f47a6b3211ac925ddfbc7c8351a6",
    url="https://dl.fbaipublicfiles.com/robojepa/wm/wm-22m/cooldown_22m_150k.pth.tar",
    license="cc-by-nc-sa-4.0", source_revision=SOURCES["robo_jepa"]["revision"],
)


def make_predictor(root, tiny=False):
    code = checked(root, "robo_jepa")
    cfg = json.loads((code / "configs/released/wm-22m/config.json").read_text())
    if (cfg["embodiment_list"][2] != "franka_omron" or cfg["num_views"] != 2
            or cfg["grid_height"] != 15 or cfg["grid_width"] != 20 or cfg["action_dim"] != 64
            or cfg.pop("encoder_version") != "v21" or cfg["attn_impl"] != "sdpa"):
        raise ValueError("Unexpected RoboJEPA release")
    if tiny:
        cfg.update(grid_height=2, grid_width=3, depth=1, num_frames=5)
    # Avoid mixing RoboJEPA's app/src namespace with that of the video encoder.
    previous = {k: m for k, m in sys.modules.items() if k == "app" or k.startswith("app.")}
    for name in previous:
        del sys.modules[name]
    pkg = ModuleType("app")
    pkg.__path__ = [str(code / "app")]
    sys.modules["app"] = pkg
    try:
        with upstream(root, "robo_jepa") as source:
            mod = source("app/robo_jepa/robo_jepa/models/predictor.py")
            return mod.vit_predictor(**cfg)
    finally:
        for name in list(sys.modules):
            if name == "app" or name.startswith("app."):
                del sys.modules[name]
        sys.modules.update(previous)


def verify_commands(actions):
    if actions.ndim != 3 or actions.shape[1:] != (13, 64) or not np.isfinite(actions).all():
        raise ValueError("Invalid 13-step action sequence")
    if (actions[:, :, 48:] != 0).any() or (abs(actions) > 1).any():
        raise ValueError("Action outside normalized range")
    raw = actions[:, :, :48].reshape(len(actions), 52, 12)
    if (raw[:, :, :4] != 0).any() or (raw[:, :, 4] != -1).any():
        raise ValueError("Base must stay still in arm mode")
    if not np.all(raw[:, :, 5:11] == raw[:1, :, 5:11]) or not np.all(np.abs(raw[:, :, 11]) == 1):
        raise ValueError("Only the binary gripper may vary")
    if (np.diff(raw[:, :, 11], axis=1) < 0).any():
        raise ValueError("Unexpected reopening during controller ladder")
    return raw


def rollout(model, initial, commands):
    k, n, _ = commands.shape
    if initial.size(0) not in (1, k) or initial.ndim != 5:
        raise ValueError("Invalid initial views")
    history = initial.expand(k, *initial.shape[1:])[:, None]
    view_ids = torch.tensor([0, 1], device=commands.device).expand(k, -1)
    embodiments = torch.full((k,), 2, device=commands.device, dtype=torch.long)
    for t in range(1, n+1):
        a = commands[:, :t]
        z, _, _, _ = model(history, actions=a, states=torch.zeros_like(a),
                            view_map=view_ids, embodiment_ids=embodiments)
        history = torch.cat([history, z[:, -1:]], 1)
    return history[:, 1:]


def costs(x, y):
    """[action or start, goal, view]. The native reduction is mean L1 over both views."""
    a, b = x.flatten(2).double(), y.flatten(2).double()
    return torch.stack([(a - target).abs().mean(-1) for target in b], 1).cpu().tolist()


class KitchenScorer:
    def __init__(self, root):
        from .giant import load_encoder, KEY, REGISTRY
        p = root / WEIGHTS["key"] / WEIGHTS["file"]
        require(p, WEIGHTS["sha256"], WEIGHTS["bytes"])
        state = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        self.net = make_predictor(root)
        self.net.load_state_dict(state["model"], strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.encoder = load_encoder(root)
        self.info = dict(**WEIGHTS, encoder=dict(key=KEY, **REGISTRY[KEY]), parameters=sum(p.numel() for p in self.net.parameters()))
        self.metadata = dict(
            task_family="action_conditioned_multiview_latent", embodiment="franka_omron", embodiment_id=2,
            input_rate=20, model_rate=5, action_key="layout_A", view_ids=[0, 1], state="zero",
            source="RoboCasa PnPCounterTop transfer with Robotiq-85 and re-rendered camera views",
            observed=0, restart_observed=40, score_step=52, image_size=[240, 320], criterion="mean L1",
            cost_axes=["row", "column", "camera"],
        )

    def encode(self, frames):
        if frames.dtype != np.uint8 or frames.shape[1:] != (2, 240, 320, 3):
            raise ValueError("Expected 240x320 pairs of native agent views")
        images = torch.from_numpy(frames.reshape(-1, 240, 320, 3)).to(DEVICE)
        images = images.permute(0, 3, 1, 2).float() / 255
        images = (images - images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / images.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        encodings = [self.encoder(x[:, :, None]) for x in images.split(6)]
        z = torch.cat(encodings).reshape(len(frames), 2, 15, 20, 1664)
        return F.layer_norm(z.float(), (1664,))

    def record(self, item):
        a = item["actions"]
        verify_commands(a)
        commands = torch.from_numpy(a).to(DEVICE).float()
        initial = self.encode(item["start"][None])
        pred = rollout(self.net, initial, commands)
        # A numeric causality audit. Rows with identical histories and commands
        # must produce identical predictions up to the first divergent chunk.
        worst = 0.0
        for k in range(1, len(a)):
            for j in range(k):
                same = np.all(a[k] == a[j], -1)
                length = int(np.cumprod(same).sum())
                if length:
                    delta = (pred[k, :length] - pred[j, :length]).abs().max()
                    worst = max(worst, float(delta))
        if worst > 1e-4:
            raise ValueError("Different predictions on a shared prefix")
        middle = self.encode(item["mid"])
        reset = rollout(self.net, middle, commands[:, 10:])[:, -1]
        truth = self.encode(item["end"])
        return dict(
            pred_true=costs(pred[:, -1], truth), true_true=costs(truth, truth),
            pred_pred=costs(pred[:, -1], pred[:, -1]), hold_true=costs(initial, truth),
            reset_true=costs(reset, truth), hold40_true=costs(middle, truth),
            pred_middle=costs(pred[:, 9], middle), middle_middle=costs(middle, middle),
            shared_prefix_max=worst,
        )
