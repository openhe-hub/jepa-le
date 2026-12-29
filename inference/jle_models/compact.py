"""Forward scoring for public 2026 PushT releases.

INTACT's direct policy uses a target and would not solve the same task.
H-JEPA's higher levels consume actions inferred from latent transitions. The
physical commands are inputs to level one. Its upper networks are not invoked.
"""

import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch
from torch import nn

from .base import DEVICE, sha
from .branches import BLOCK, LEWM_STATS_SOURCE, normalize_images, standardize
from .source import SOURCES, upstream


def vi_t_compat(state):
    """Transformers 5 ViT naming to the pinned 4.57 layout. Tensors are unchanged."""
    names = {
        ".attention.q_proj.": ".attention.attention.query.",
        ".attention.k_proj.": ".attention.attention.key.",
        ".attention.v_proj.": ".attention.attention.value.",
        ".attention.o_proj.": ".attention.output.dense.",
        ".mlp.fc1.": ".intermediate.dense.",
        ".mlp.fc2.": ".output.dense.",
    }
    out = {}
    for key, value in state.items():
        if key.startswith(("encoder.layers.", "encoder.encoder.layers.")):
            key = key.replace("encoder.layers.", "encoder.encoder.layer.", 1)
            for src, target in names.items():
                key = key.replace(src, target)
        if key in out:
            raise ValueError("Non-unique converted state key")
        out[key] = value
    return out


def tiny_encoder():
    from transformers import ViTConfig, ViTModel
    return ViTModel(
        ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                  intermediate_size=768, image_size=224, patch_size=14),
        add_pooling_layer=False, use_mask_token=False,
    )


def make_salt(root):
    with upstream(root, "SALT") as source:
        layers = source("salt/models/layers.py")
        jepa = source("salt/models/jepa.py")
        affine = source("salt/models/transition.py").StateAffineTransition
        return jepa.JEPA(
            tiny_encoder(), affine(dim=192, cond_dim=192, num_modes=16, spectral=True, s_init=3.0),
            layers.ActionEncoder(input_dim=10, emb_dim=192),
            projector=layers.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d),
        )


def make_intact(root):
    with upstream(root, "INTACT-JEPA") as source:
        m = source("module.py")
        jepa = source("jepa.py")
        encoder = tiny_encoder()
        predictor = m.ARPredictor(
            num_frames=3, input_dim=192, hidden_dim=192, output_dim=192,
            depth=6, heads=16, mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0,
        )
        def projection():
            return m.MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
        actor = m.IntentActionActor(embed_dim=192, action_emb_dim=192, action_dim=10)
        return jepa.JEPA(
            encoder=encoder, predictor=predictor, action_encoder=m.Embedder(input_dim=10, emb_dim=192),
            projector=projection(), pred_proj=projection(), intent_actor=actor,
            intent_mode="goal_displacement", predict_residual=False,
        )


def intact_state(path):
    # Read precisely the released PushT state dict. Do not extract archive paths.
    target = "checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt"
    with tarfile.open(path, mode="r|gz") as archive:
        for item in archive:
            if item.name == target and item.isfile() and item.size == 83947776:
                raw = io.BytesIO(archive.extractfile(item).read())
                return torch.load(raw, map_location="cpu", weights_only=True)
    raise ValueError("Missing INTACT PushT checkpoint")


def make_hjepa_bottom(root):
    with upstream(root, "H-JEPA") as source:
        previous = sys.modules.get("loss")
        sys.modules["loss"] = source("h_jepa/loss.py")
        try:
            m = source("h_jepa/models/module.py")
        finally:
            if previous is None:
                del sys.modules["loss"]
            else:
                sys.modules["loss"] = previous
        j = source("h_jepa/models/jepa.py")
        predictors = source("h_jepa/models/predictors/predictors.py")
        vit = source("h_jepa/models/encoders/hf_vit.py")
        encoder = vit.create_hf_vit(size="tiny", patch_size=14, image_size=224, use_mask_token=True)
        predictor = predictors.ARPredictor(
            num_frames=3, input_dim=192, hidden_dim=192, output_dim=192, depth=4,
            heads=8, mlp_dim=1024, dim_head=64, dropout=0.1, emb_dropout=0.,
        )
        def projection():
            return m.build_projector({"type": "mlp"}, input_dim=192, output_dim=192)
        return j.JEPA(
            j.ProjectedEncoder(encoder, projection()),
            j.ProjectedPredictor(predictor, projection()),
            m.Embedder(input_dim=10, emb_dim=192), level=1, target_length=4,
        )


class Record:
    """Data container. No call to a constructor or hook from the released object."""

    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        self.state = state


# The pinned H-JEPA file stores an entire module tree. Replace the named objects
# with inert records and use the restricted tensor loader. No unpickled model,
# callable or activation is used. Construct our network from reviewed files.
HJ_NAMES = """
models.encoders.seq_encoder.PerStepMLP models.encoders.seq_encoder.SequenceEncoder
models.hjepa.HJEPA models.jepa.JEPA models.jepa.ProjectedEncoder models.jepa.ProjectedPredictor
models.module.Attention models.module.ConditionalBlock models.module.Embedder models.module.FeedForward
models.module.MLP models.module.ResidualLatentMLP models.module.Transformer models.predictors.predictors.ARPredictor
torch._C._nn.gelu torch.nn.functional.relu torch.nn.modules.activation.GELU
torch.nn.modules.activation.MultiheadAttention torch.nn.modules.activation.SiLU torch.nn.modules.activation.Softmax
torch.nn.modules.batchnorm.BatchNorm1d torch.nn.modules.container.ModuleList torch.nn.modules.container.Sequential
torch.nn.modules.conv.Conv1d torch.nn.modules.conv.Conv2d torch.nn.modules.dropout.Dropout
torch.nn.modules.linear.Identity torch.nn.modules.linear.Linear torch.nn.modules.linear.NonDynamicallyQuantizableLinear
torch.nn.modules.normalization.LayerNorm torch.nn.modules.transformer.TransformerEncoder
torch.nn.modules.transformer.TransformerEncoderLayer transformers.activations.GELUActivation
transformers.models.vit.configuration_vit.ViTConfig transformers.models.vit.modeling_vit.ViTAttention
transformers.models.vit.modeling_vit.ViTEmbeddings transformers.models.vit.modeling_vit.ViTLayer
transformers.models.vit.modeling_vit.ViTMLP transformers.models.vit.modeling_vit.ViTModel
transformers.models.vit.modeling_vit.ViTPatchEmbeddings
numpy.dtype numpy.ndarray numpy._core.multiarray._reconstruct
""".split()


def records(file):
    with torch.serialization.safe_globals([(Record, key) for key in HJ_NAMES]):
        return torch.load(file, map_location="cpu", weights_only=True)


def collect_state(node, prefix=""):
    result = {}
    state = node.state
    for kind in ("_parameters", "_buffers"):
        for name, t in state[kind].items():
            if t is not None and name not in state["_non_persistent_buffers_set"]:
                if not torch.is_tensor(t):
                    raise TypeError("Expected an ordinary tensor or parameter")
                result[prefix + name] = t
    for name, child in state["_modules"].items():
        if child is not None:
            result.update(collect_state(child, prefix + name + "."))
    return result


def hjepa_state(path):
    model = records(path)
    levels = model.state["_modules"]["jepas"].state["_modules"]
    if set(levels) != {"0", "1"} or levels["0"].state["level"] != 1:
        raise ValueError("Incorrect hierarchy")
    return collect_state(levels["0"])


def hjepa_stats(path):
    normalizer = records(path)
    data, meta = normalizer["stats"]["action"], normalizer["metadata"]
    if (data["count"], meta["dataset_name"], meta["std_ddof"]) != (2336736, "pusht_expert_train", 1):
        raise ValueError("Unexpected H-JEPA training statistics")
    result = {}
    for key in ("mean", "std"):
        state = data[key].state
        if len(state[-1]) != 8:
            raise ValueError("Expected two little-endian float32 action components")
        result["action_" + key] = np.frombuffer(state[-1], dtype="<f4").astype(float).tolist()
    if not (np.allclose(result["action_mean"], [-0.00781256, 0.00686069], atol=1e-4)
            and np.allclose(result["action_std"], [0.208467, 0.206749], atol=1e-4)):
        raise ValueError("Action units or statistics changed")
    return result


class Compact:
    def __init__(self, folder, info):
        self.hierarchical = info["key"] == "hjepa_pt"
        if self.hierarchical:
            from .registry import checked_weights
            stats_folder, normalizer = checked_weights(folder.parent, "hjepa_stats")
            self.stats = hjepa_stats(stats_folder / normalizer["file"])
            stats_sha = normalizer["sha256"]
            state = hjepa_state(folder / info["file"])
            self.net = make_hjepa_bottom(folder.parent)
            context = "H-JEPA L2, level one only, seed 42"
            source = "H-JEPA"
        else:
            path = Path(__file__).with_name("pusht_stats.json")
            self.stats = json.loads(path.read_text())
            if self.stats["training_hash"] != LEWM_STATS_SOURCE or self.stats["ddof"] != 0:
                raise ValueError("Unexpected training normalizer")
            stats_sha = sha(path)
            if info["key"] == "salt_pt":
                state = torch.load(folder / info["file"], map_location="cpu", weights_only=True)
                self.net = make_salt(folder.parent)
                context = "SALT, action-conditioned affine transition"
                source = "SALT"
            else:
                state = intact_state(folder / info["file"])
                self.net = make_intact(folder.parent)
                context = "INTACT E1, forward head only, seed 3072"
                source = "INTACT-JEPA"
        self.net.load_state_dict(vi_t_compat(state), strict=True)
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.info = dict(
            **info, component=context, source_revision=SOURCES[source]["revision"],
            image_norm="ImageNet", stats_sha=stats_sha, proprio=False, context_blocks=1 if source == "SALT" else 3,
            normalized_action_mean=self.stats["action_mean"], normalized_action_std=self.stats["action_std"],
        )

    def encode(self, frame, proprio):
        x = normalize_images(frame)
        if self.hierarchical:
            return {"visual": self.net.encoder(x)}
        return {"visual": self.net.encode({"pixels": x[:, None]})["emb"][:, 0]}

    def predict(self, start, actions):
        k, frames, dim = actions.shape
        blocks = standardize(actions, self.stats, "action").reshape(k, frames // BLOCK, dim * BLOCK)
        enc = self.net.action_embed if self.hierarchical else self.net.action_encoder
        cond = enc(blocks)
        z = [start["visual"]]
        for i in range(blocks.size(1)):
            lo = max(0, i + 1 - self.info["context_blocks"])
            z.append(self.net.predict(torch.stack(z[lo:], dim=1), cond[:, lo:i+1])[:, -1])
        return {"visual": torch.stack(z[1:], dim=1)}
