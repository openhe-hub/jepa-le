"""Open-loop PushT diagnostics with controlled restarts and per-action distances.

Each group shares the same start. Only the start and the candidate action
sequences enter a forward rollout. A separate restart sees the real frame at
step 15, with no access to the remaining observations. Reranking is external.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .base import DEVICE, sha
from .source import SOURCES, upstream

LEWM_STATS_SOURCE = "b6ebd9ac94bbe9e383f6e7a9cd92d74e9aa665ea57b758ed3717b0ee7df8d4fb"
# Constants in facebookresearch/jepa-wms/app/plan_common/datasets/pusht_dset.py.
META_STATS = {
    "action_mean": [-0.0087, 0.0068],
    "action_std": [0.2019, 0.2002],
    "proprio_mean": [236.6155, 264.5674, -2.93032027, 2.54307914],
    "proprio_std": [101.1202, 87.0112, 74.84556075, 74.14009094],
}
ALPHA = 0.1
BLOCK = 5
RESTART = 15


def standardize(x, stats, field):
    center, scale = [x.new_tensor(stats[field + "_" + n]) for n in ("mean", "std")]
    if center.shape != (x.size(-1),) or scale.shape != center.shape or not torch.all(scale > 0):
        raise ValueError("Invalid training statistics")
    return (x - center) / scale


def normalize_images(frames, half=False):
    if frames.dtype != np.uint8 or frames.shape[1:] != (224, 224, 3):
        raise ValueError("Expected native PushT 224px renders")
    pixels = torch.from_numpy(np.ascontiguousarray(frames)).to(DEVICE).float().permute(0, 3, 1, 2) / 255
    if half:
        return 2 * pixels - 1
    mu = pixels.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = pixels.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (pixels - mu) / sd


def make_lewm(root):
    from transformers import ViTConfig, ViTModel
    with upstream(root, "stable-worldmodel") as source:
        model = source("stable_worldmodel/wm/lewm/lewm.py")
        mod = source("stable_worldmodel/wm/lewm/module.py")
        cfg = ViTConfig(
            hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
            intermediate_size=768, image_size=224, patch_size=14,
        )
        encoder = ViTModel(cfg, add_pooling_layer=False, use_mask_token=False)
        predictor = mod.Predictor(
            num_frames=3, input_dim=192, hidden_dim=192, output_dim=192,
            depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0,
        )
        def mlp():
            return mod.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
        return model.LeWM(encoder, predictor, mod.Embedder(input_dim=10, emb_dim=192), mlp(), mlp())


class LeWM:
    def __init__(self, folder, info):
        stats_path = Path(__file__).with_name("pusht_stats.json")
        self.stats = json.loads(stats_path.read_text())
        if (self.stats["training_hash"], self.stats["count"], self.stats["ddof"]) != (LEWM_STATS_SOURCE, 2336736, 0):
            raise ValueError("Unexpected LeWM training set")
        if not np.allclose(self.stats["action_mean"], [-0.007812564379916172, 0.006860687229453032], rtol=0, atol=1e-12):
            raise ValueError("Unexpected LeWM action center")
        if not np.allclose(self.stats["action_std"], [0.20846744284501714, 0.20674862637362224], rtol=0, atol=1e-12):
            raise ValueError("Unexpected LeWM action scale")
        self.net = make_lewm(folder.parent)
        state = torch.load(folder / info["file"], weights_only=True, map_location="cpu")
        self.net.load_state_dict(state, strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, params=sum(p.numel() for p in self.net.parameters()), proprio=False,
            image_norm="ImageNet", context_blocks=3, stats_sha=sha(stats_path),
            source_revision=SOURCES["stable-worldmodel"]["revision"],
        )

    def encode(self, frame, proprio):
        x = normalize_images(frame)[:, None]
        return {"visual": self.net.encode({"pixels": x})["emb"][:, 0]}

    def predict(self, start, actions):
        # The canonical implementation accumulates the latent sequence causally.
        # Pass cached embeddings so the visual encoder sees the initial state only.
        k, t, d = actions.shape
        emb = start["visual"]
        if emb.shape != (k, 192):
            raise ValueError("Wrong LeWM state")
        act = standardize(actions, self.stats, "action").reshape(k, t // BLOCK, d * BLOCK)
        cond = self.net.action_encoder(act)
        prediction = [emb]
        for i in range(t // BLOCK):
            left = max(0, i - 2)
            window = torch.stack(prediction[left:], dim=1)
            result = self.net.predict(window, cond[:, left:i+1])
            prediction.append(result[:, -1])
        return {"visual": torch.stack(prediction[1:], dim=1)}


def meta_modules(root, dino):
    with upstream(root, "jepa-wms") as source:
        embedding = source("app/plan_common/models/prop_embedding.py").ProprioceptiveEmbedding
        def dense(in_dim, dim):
            return embedding(num_frames=4, tubelet_size=1, in_chans=in_dim, tokens_per_step=1,
                             embed_dim=dim, shift_input=False, use_mlp=False)
        if dino:
            vit = source("app/plan_common/models/vit.py")
            net = vit.ViTPredictor(
                depth=6, heads=16, mlp_dim=2048, dropout=0.1,
                num_patches=256, num_frames=4, dim=414, use_sdpa=True,
            )
            return dict(predictor=net, action_encoder=dense(10, 10), proprio_encoder=dense(4, 20))
        adaln = source("app/plan_common/models/AdaLN_vit.py")
        net = adaln.vit_predictor_AdaLN(
            img_size=224, patch_size=14, num_frames=4, tubelet_size=1, embed_dim=384,
            predictor_embed_dim=384, depth=6, num_heads=16, use_silu=False, use_rope=True,
            local_window=(3, -1, -1), use_activation_checkpointing=False, action_dim=10,
            proprio_dim=4, act_mlp=False, prop_mlp=False, proprio_encoder_inpred=False,
            action_encoder_inpred=True, proprio_encoding="feature", proprio_emb_dim=16,
            proprio_tokens=0,
        )
        return dict(predictor=net, proprio_encoder=dense(4, 16))


def strict_head(head, tensors):
    state = {name.removeprefix("module."): v for name, v in tensors.items()}
    head.load_state_dict(state, strict=True)
    return head.eval().requires_grad_(False).to(DEVICE)


class MetaWM:
    """Frozen released PushT heads. Match the two-frame context and action blocks."""

    def __init__(self, folder, info):
        from .dino import SMALL, dinov2
        from .prepare import require

        self.dino = info["key"] == "dinowm_pt"
        enc = SMALL
        path = folder.parent / enc["key"] / enc["file"]
        require(path, enc["sha256"], enc["bytes"])
        self.encoder = dinov2(folder.parent)
        self.encoder.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        self.encoder.eval().requires_grad_(False).to(DEVICE)
        weights = torch.load(folder / info["file"], weights_only=True, map_location="cpu", mmap=True)
        self.modules = {
            key: strict_head(module, weights[key])
            for key, module in meta_modules(folder.parent, self.dino).items()
        }
        self.info = dict(
            **info, encoder=enc, proprio=True, context_blocks=2, stats=META_STATS,
            source_revision=SOURCES["jepa-wms"]["revision"],
            image_norm="0.5/0.5" if self.dino else "ImageNet",
            predictor_params=sum(p.numel() for m in self.modules.values() for p in m.parameters()),
        )

    def encode(self, frame, proprio):
        x = normalize_images(frame, half=self.dino)
        patches = self.encoder.forward_features(x)["x_norm_patchtokens"]
        prop = standardize(torch.from_numpy(np.ascontiguousarray(proprio)).to(DEVICE).float(), META_STATS, "proprio")
        aux = self.modules["proprio_encoder"](prop[:, None])[:, 0].expand(-1, 256, -1)
        if patches.shape != (len(frame), 256, 384):
            raise ValueError("Wrong DINOv2 patch geometry")
        return {"visual": patches, "proprio": aux}

    def predict(self, start, actions):
        k, t, d = actions.shape
        act = standardize(actions, META_STATS, "action").reshape(k, t // BLOCK, d * BLOCK)
        if self.dino:
            act = self.modules["action_encoder"](act).expand(-1, -1, 256, -1)
        vis, prop = [start["visual"]], [start["proprio"]]
        for i in range(t // BLOCK):
            x, p = torch.stack(vis[-2:], 1), torch.stack(prop[-2:], 1)
            a = act[:, max(0, i-1):i+1]
            if self.dino:
                observed = torch.cat([x, p, a], -1).flatten(1, 2)
                y = self.modules["predictor"](observed)
                vhat, phat, _ = y[:, -256:].split((384, 20, 10), -1)
            else:
                observed = x.reshape(k, x.size(1), 1, 16, 16, 384)
                y, _, z = self.modules["predictor"](observed, a, p)
                vhat, phat = y[:, -1], z[:, -1]
            vis.append(vhat)
            prop.append(phat)
        return {"visual": torch.stack(vis[1:], 1), "proprio": torch.stack(prop[1:], 1)}


def distances(a, b):
    """MSE in original feature units, fp64. Row i is a rollout, column j is a target."""
    x, y = a.flatten(1).double(), b.flatten(1).double()
    return torch.stack([(x - point).square().mean(1) for point in y], dim=1)


def compare(pred, truth, start, order, reset=None, midpoint=None):
    pt = distances(pred, truth)
    out = dict(
        pred_true=pt, pred_pred=distances(pred, pred), true_true=distances(truth, truth),
        hold_true=distances(start, truth), shuffled_true=pt[order],
        pred_init=distances(pred, start[:1])[:, 0], true_init=distances(truth, start[:1])[:, 0],
    )
    if reset is not None:
        out.update(restart_true=distances(reset, truth), hold15_true=distances(midpoint, truth),
                   restart_init=distances(reset, start[:1])[:, 0])
    return out


def evaluate(net, rgb, actions, proprio):
    k, t, d = actions.shape
    if k < 2 or t != 25 or d != 2 or rgb.shape != (k, t + 1, 224, 224, 3) or proprio.shape != (k, t + 1, 4):
        raise ValueError("Unexpected PushT branch geometry")
    if not np.isfinite(actions).all() or not np.isfinite(proprio).all():
        raise ValueError("Non-finite action or proprioception")
    if not (np.all(rgb[:, 0] == rgb[0, 0]) and np.all(proprio[:, 0] == proprio[0, 0])):
        raise ValueError("Different initial states")
    act = torch.from_numpy(np.ascontiguousarray(actions)).to(DEVICE).float()
    # Encode each common start only once. No goal, future state, or future picture
    # is used until after the complete open-loop predictions have been created.
    z0 = net.encode(rgb[:1, 0], proprio[:1, 0])
    start = {key: z.expand(k, *z.shape[1:]) for key, z in z0.items()}
    pred = net.predict(start, act)
    mid = net.encode(rgb[:, RESTART], proprio[:, RESTART])
    reset = net.predict(mid, act[:, RESTART:])
    order = list(range(1, k)) + [0]
    steps = {}
    for h in range(BLOCK, t+1, BLOCK):
        true = mid if h == RESTART else net.encode(rgb[:, h], proprio[:, h])
        per = {}
        for kind in start:
            r = None if h <= RESTART else reset[kind][:, (h - RESTART) // BLOCK - 1]
            per[kind] = compare(pred[kind][:, h // BLOCK - 1], true[kind], start[kind], order, r, mid[kind])
        if "proprio" in start:
            per["combined"] = {n: v + ALPHA * per["proprio"][n] for n, v in per["visual"].items()}
        steps[str(h)] = {kind: {n: v.cpu().tolist() for n, v in distances_.items()} for kind, distances_ in per.items()}
    return dict(steps=steps, shuffle_index=order)


class BranchScorer:
    def __init__(self, folder, info):
        if info["key"] == "l2wm_pt":
            from .lowrank import LowRank
            self.net = LowRank(folder, info)
        elif info["key"] in ("epi_pt","flexi_pt"):
            from .chunked import EpiWM, FlexiWorld
            self.net = (EpiWM if info["key"] == "epi_pt" else FlexiWorld)(folder, info)
        elif info["key"] == "lewam_pt":
            from .lewam import LeWAM
            self.net = LeWAM(folder, info)
        elif info["key"] in ("hjepa_pt", "intact_pt", "salt_pt"):
            from .compact import Compact
            self.net = Compact(folder, info)
        else:
            self.net = LeWM(folder, info) if info["key"] == "lewm_pt" else MetaWM(folder, info)
        self.info = self.net.info
        self.metadata = dict(
            action_block=BLOCK, observed=[0], restart_observed=[RESTART], steps=list(range(5, 26, 5)),
            metric="MSE", visual_proprio_weight=ALPHA if self.info["proprio"] else None,
            units="relative 2D control per frame (100 simulator units per control unit)",
            shuffle="cyclic derangement of pre-randomized action rows, no rerun",
        )

    def record(self, item):
        return evaluate(self.net, item["rgb"], item["actions"], item["proprio"])
