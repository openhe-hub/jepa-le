"""FlexiWorld and EpiWM. Restrict both to forward prediction on supplied actions."""

import importlib
import json
import math
from pathlib import Path
from numbers import Integral
import sys
from types import ModuleType

import numpy as np
import torch
from torch import nn

from .base import DEVICE
from .branches import BLOCK, LEWM_STATS_SOURCE, make_lewm, normalize_images, standardize
from .compact import tiny_encoder, vi_t_compat
from .source import SOURCES, checked


def normalization(population, sample):
    """Convert the source-verified population SD to the sample SD if needed."""
    if population["ddof"] != 0 or population["count"] < 2:
        raise ValueError("Expected finite-action population statistics")
    count = population["count"]
    factor = math.sqrt(count / (count-1)) if sample else 1.0
    out = dict(
        action_mean=population["action_mean"], action_std=[float(x) * factor for x in population["action_std"]],
        ddof=int(sample), count=count, training_hash=population["training_hash"],
    )
    if len(out["action_mean"]) != 2 or len(out["action_std"]) != 2 or not np.all(np.asarray(out["action_std"]) > 0):
        raise ValueError("Expected two action components")
    return out


class OutputNorm(nn.Module):
    """The EpiWM release adds a non-affine BN after LeWM's original projector."""
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp
        self.out_norm = nn.BatchNorm1d(192, affine=False)

    def forward(self, z):
        return self.out_norm(self.mlp(z))


def make_flexi(root):
    code = checked(root, "FlexiWorld")
    previous = {k: v for k, v in sys.modules.items() if k.partition(".")[0] == "flexiworld"}
    for name in previous:
        del sys.modules[name]
    package = ModuleType("flexiworld")
    package.__path__ = [str(code / "src" / "flexiworld")]
    sys.modules["flexiworld"] = package
    try:
        layers = importlib.import_module("flexiworld.models.layers")
        actions = importlib.import_module("flexiworld.models.action")
        model_type = importlib.import_module("flexiworld.models.world_model").VarKJEPA
        predictor = layers.ARPredictor(
            num_frames=3, input_dim=192, hidden_dim=192, output_dim=192, depth=6,
            heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.,
        )
        def projector():
            return layers.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
        return model_type(
            encoder=tiny_encoder(), predictor=predictor,
            action_encoder=actions.VarKActionEncoder(action_dim=2, emb_dim=192, k_max=10),
            projector=projector(), pred_proj=projector(), primitive_dim=2, k_max=10, prev_mode="k1",
            intent_actor=actions.ARPrimitiveActor(
                embed_dim=192, action_emb_dim=192, action_dim=2, k_max=10,
                use_k_token=False, use_temporal_conditioning=False,
            ),
            intent_mode="goal_displacement", predict_residual=False, actor_warmstart=True,
        )
    finally:
        for name in list(sys.modules):
            if name.partition(".")[0] == "flexiworld":
                del sys.modules[name]
        sys.modules.update(previous)


def source_stats(folder, rooms):
    if rooms:
        from .rooms import STATS
        if STATS["count"] != 910809 or STATS["training_hash"] != (
            "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"
        ):
            raise ValueError("Mismatched TwoRoom training data")
        return STATS
    stats = json.loads(Path(__file__).with_name("pusht_stats.json").read_text())
    if stats["training_hash"] != LEWM_STATS_SOURCE or stats["count"] != 2336736:
        raise ValueError("Mismatched PushT training data")
    return stats


class Forecast:
    def __init__(self, folder, info):
        is_flexi = info["key"].startswith("flexi_")
        self.stats = normalization(source_stats(folder, info["key"].endswith("_rooms")), sample=is_flexi)
        self.net, source = self.create(folder.parent)
        weights = torch.load(folder / info["file"], map_location="cpu", weights_only=True)
        self.net.load_state_dict(vi_t_compat(weights), strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, source_revision=SOURCES[source]["revision"], parameters=sum(p.numel() for p in self.net.parameters()),
            context_blocks=3, image_norm="ImageNet", stats=self.stats, proprio=False,
            component="forward only, block length 5" if is_flexi else "LeWM with epiplexity and output normalization",
        )

    def encode(self, frame, proprio):
        x = normalize_images(frame)
        return {"visual": self.net.encode({"pixels": x[:, None]})["emb"][:, 0]}

    def from_embeddings(self, start, encoded):
        states = [start["visual"]]
        for i in range(encoded.size(1)):
            left = max(i - 2, 0)
            window = torch.stack(states[left:], 1)
            prediction = self.net.predict(window, encoded[:, left:i+1])[:, -1]
            states.append(prediction)
        return torch.stack(states[1:], 1)


class EpiWM(Forecast):
    def create(self, root):
        net = make_lewm(root)
        net.projector = OutputNorm(net.projector)
        return net, "stable-worldmodel"

    def predict(self, start, actions):
        if actions.size(1) % BLOCK or actions.size(-1) != 2:
            raise ValueError("EpiWM expects complete blocks of five actions")
        normalized = standardize(actions, self.stats, "action").reshape(len(actions), -1, 2*BLOCK)
        return {"visual": self.from_embeddings(start, self.net.action_encoder(normalized))}


class FlexiWorld(Forecast):
    def create(self, root):
        return make_flexi(root), "FlexiWorld"

    def predict_schedule(self, start, actions, lengths):
        """One state per block. No actor, previous expert actions or goals."""
        lengths = tuple(lengths)
        if (actions.ndim != 3 or actions.shape[2] != 2 or not lengths or
                any(not isinstance(k, Integral) or not 1 <= k <= 10 for k in lengths)
                or sum(lengths) != actions.size(1)):
            raise ValueError("Action chunks must have 1 to 10 steps and consume the exact command stream")
        normalized = standardize(actions, self.stats, "action")
        # Use the released causal block encoder. Read each block at its
        # last real token, ignoring right padding and subsequent commands.
        blocks = normalized.split(lengths, dim=1)
        padded = torch.stack([torch.nn.functional.pad(v, (0, 0, 0, 10-v.size(1))) for v in blocks], 1)
        k = torch.tensor(lengths, dtype=torch.long, device=actions.device).expand(len(actions), -1)
        encoded = self.net.action_encoder(padded.flatten(2), k=k)
        return self.from_embeddings(start, encoded)

    def predict(self, start, actions):
        blocks = [BLOCK] * (actions.size(1) // BLOCK)
        return {"visual": self.predict_schedule(start, actions, blocks)}
