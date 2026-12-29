"""DFoT-K600 inference with paired random numbers and an independent-seed control.

The Kinetics VAE processes independent four-frame groups. Five historical
observations (leading group padded according to the release) give two latents.
Generate three more latents with the original 50-step conditional DDIM sampler.
Only the first generated group is evaluated against the two four-frame choices.
"""

from collections import defaultdict
from contextlib import contextmanager
import hashlib
from importlib import import_module
import sys
from types import ModuleType

import numpy as np
import torch
from torch.nn import functional as F

from .base import DEVICE
from .fair import BLANK
from .compact import Record
from .source import SOURCES, checked

SOURCE = "diffusion-forcing-transformer"
SEEDS = (3072, 3073, 3074)
CFG_NAMES = (
    "omegaconf.base.ContainerMetadata", "omegaconf.base.Metadata",
    "omegaconf.dictconfig.DictConfig", "omegaconf.listconfig.ListConfig",
    "omegaconf.nodes.AnyNode", "typing.Any",
)


def disabled(*args, **kwargs):
    raise RuntimeError("Network checkpoint helpers unavailable in offline inference")


@contextmanager
def definitions(root):
    """Import the released K600 backbone and VAE without its experiment launcher.

    The original module-level checkpoint download helpers are never used.
    Restrict the available backbone to DiT3D and reject other architectures.
    """
    files = checked(root, SOURCE)
    saved = {k: v for k, v in sys.modules.items()
             if k in ("algorithms", "utils") or k.startswith(("algorithms.", "utils."))}
    for name in saved:
        del sys.modules[name]
    modules = str(root / "dfot_libs")
    sys.path.insert(0, modules)
    try:
        from omegaconf import OmegaConf
        package = ModuleType("algorithms")
        package.__path__ = [str(files / "algorithms")]
        sys.modules["algorithms"] = package
        utils = ModuleType("utils")
        utils.__path__ = []
        sys.modules["utils"] = utils
        blocked = ModuleType("utils.ckpt_utils")
        for func in ("is_wandb_run_path", "is_hf_path", "wandb_to_local_path", "download_pretrained"):
            setattr(blocked, func, disabled)
        sys.modules["utils.ckpt_utils"] = blocked

        vae = import_module("algorithms.vae.video_vae.model").VideoVAE
        backbones = import_module("algorithms.dfot.backbones")
        backbones.DiT3D = import_module("algorithms.dfot.backbones.dit.dit3d").DiT3D
        for name in ("Unet3D", "DiT3DPose", "UViT3D", "UViT3DPose"):
            setattr(backbones, name, disabled)
        diffusion = import_module("algorithms.dfot.diffusion.discrete_diffusion").DiscreteDiffusion
        yield OmegaConf, files, vae, diffusion
    finally:
        sys.path.remove(modules)
        for name in list(sys.modules):
            if name in ("algorithms", "utils") or name.startswith(("algorithms.", "utils.")):
                del sys.modules[name]
        sys.modules.update(saved)


def read_vae(path):
    # Model config in the Lightning checkpoint is stored as a Python object.
    # Read tensor weights only. Use the reviewed training YAMLs for architecture.
    with torch.serialization.safe_globals([dict, list, int, defaultdict] + [(Record, k) for k in CFG_NAMES]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not ckpt.get("pretrained_ema"):
        raise ValueError("Expected the public EMA release")
    return {k.removeprefix("vae."): v for k, v in ckpt["state_dict"].items() if k.startswith("vae.")}


def build(root, tiny=False):
    """Assemble the published inference configuration. Tiny mode is for unit tests only."""
    with definitions(root) as (conf, files, vae_type, diffusion):
        folder = files / "configurations"
        data = conf.load(folder / "dataset" / "kinetics_600.yaml")
        alg = conf.load(folder / "algorithm" / "dfot_video.yaml")
        gen = conf.load(folder / "dataset_experiment" / "kinetics_600_video_generation.yaml")
        backbone = conf.merge(
            conf.load(folder / "algorithm" / "backbone" / "dit3d.yaml"),
            gen.algorithm.backbone, conf.load(folder / "shortcut" / "DiT" / "XL.yaml").algorithm.backbone,
        )
        noise = conf.merge(alg.diffusion, gen.algorithm.diffusion)
        arch = conf.merge(
            conf.load(folder / "algorithm" / "video_vae.yaml").model,
            conf.load(folder / "dataset_experiment" / "kinetics_600_video_latent_learning.yaml").algorithm.model,
        )
        if data.context_length != 5 or data.max_frames != 17 or alg.tasks.prediction.history_guidance.name != "conditional":
            raise ValueError("Unsupported video protocol")
        if (backbone.name, noise.objective, noise.sampling_timesteps, noise.ddim_sampling_eta) != ("dit3d", "pred_v", 50, 0):
            raise ValueError("Unexpected sampling objective")
        if arch.is_causal or arch.temporal_length != 4 or arch.first_padding_mode != "zero" or arch.z_channels != 16:
            raise ValueError("Unexpected VAE temporal alignment")
        arch.resolution = int(data.resolution)
        arch.embed_dim = int(arch.z_channels)
        if tiny:
            arch.hidden_size, arch.resolution = 32, 32
            backbone.hidden_size, backbone.num_heads, backbone.depth = 72, 3, 1
        kwargs = conf.to_container(arch, resolve=True)
        vae = vae_type(**{k: tuple(v) if isinstance(v, list) else v for k, v in kwargs.items()})
        resolution = arch.resolution // 8
        sampler = diffusion(noise, backbone, torch.Size((16, resolution, resolution)), 5, 0)
        stats = [torch.tensor(conf.to_container(x), dtype=torch.float32)[None, None]
                 for x in (data.data_mean, data.data_std)]
    return vae, sampler, stats


def images(rgb, side=128):
    batch, frames, h, w, _ = rgb.shape
    x = torch.from_numpy(np.ascontiguousarray(rgb)).to(DEVICE).reshape(-1, h, w, 3)
    x = x.float().permute(0, 3, 1, 2) / 255
    x = F.interpolate(x, (side, side), mode="bilinear", align_corners=False, antialias=True)
    return x.reshape(batch, frames, 3, side, side)


def seed_for(common, seed):
    """Use only the shared last history image. No target or order dependence."""
    prefix = int(seed).to_bytes(4, "big")
    return int.from_bytes(hashlib.sha256(prefix + common.tobytes()).digest()[:8], "big") % 2**63


def innovations(seed, n, c=16, resolution=16):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Same posterior innovations and same future noise for all conditions.
    z = torch.randn(1, 5, c, resolution, resolution, generator=generator, dtype=torch.float32)
    return z[:, :2].expand(n, -1, -1, -1, -1), z[:, 2:].expand(n, -1, -1, -1, -1)


def conditional_sample(sampler, context, future_noise, use_amp=False):
    """Equivalent to conditional history guidance with scale 1 and no external condition."""
    if sampler.ddim_sampling_eta != 0 or context.size(1) != 2 or future_noise.size(1) != 3:
        raise ValueError("Expected two clean and three generated latent slots")
    states = torch.cat((context, future_noise.clamp(-sampler.clip_noise, sampler.clip_noise)), 1)
    b, t = states.shape[:2]
    steps = torch.arange(sampler.sampling_timesteps, -1, -1, device=states.device)
    times = sampler.ddim_idx_to_noise_level(steps)[:, None, None].expand(-1, b, t).clone()
    times[:, :, :2] = -1
    for a, b_step in zip(times[:-1], times[1:]):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            states = sampler.sample_step(states, a, b_step, None)
    if not torch.equal(states[:, :2], context):
        raise ValueError("Changed context tokens")
    return states[:, 2:]


def sample(vae, sampler, stats, history, seeds, use_amp):
    # No candidate images are passed to the VAE or the diffusion model.
    posterior = vae.encode(2.0 * history.transpose(1, 2) - 1.0)
    mu, sd = posterior.mean.transpose(1, 2), posterior.std.transpose(1, 2)
    if mu.size(1) != 2:
        raise ValueError("Context did not map to two latent slots")
    noises = [innovations(seed, len(history), mu.shape[2], mu.shape[-1]) for seed in seeds]
    ctx_noise, future_noise = [torch.cat(parts).to(history.device) for parts in zip(*noises)]
    z = mu.repeat(len(seeds), 1, 1, 1, 1) + sd.repeat(len(seeds), 1, 1, 1, 1) * ctx_noise
    mean, scale = stats
    forecast = conditional_sample(sampler, (z - mean) / scale, future_noise, use_amp=use_amp)
    # Public VAE is noncausal within each four-frame group and independent
    # between groups. Decoding just the first group changes no scored pixels.
    decoded = vae.decode((forecast[:, :1] * scale + mean).transpose(1, 2), desired_length=4)
    return (decoded.transpose(1, 2) * 0.5 + 0.5).clamp(0, 1).unflatten(0, (len(seeds), len(history)))


def per_seed_metrics(pred, candidates, keep):
    """[seeds,conditions,T,C,H,W] and [2,T,C,H,W]. Lower is better."""
    x = pred[..., keep].double().flatten(2)
    y = candidates[..., keep].double().flatten(1)
    return dict(
        mse=torch.stack([(x - target).square().mean(-1) for target in y], -1),
        l1=torch.stack([(x - target).abs().mean(-1) for target in y], -1),
    )


class DiffusionScorer:
    def __init__(self, folder, info):
        from .registry import checked_weights
        path, vae_data = checked_weights(folder.parent, "dfot_vae")
        self.vae, self.sampler, stats = build(folder.parent)
        vae_state = read_vae(path / vae_data["file"])
        self.vae.load_state_dict(vae_state, strict=True)
        ckpt = torch.load(folder / info["file"], map_location="cpu", weights_only=True, mmap=True)
        if not ckpt.get("pretrained_ema"):
            raise ValueError("Expected DFoT EMA weights")
        state = {k.removeprefix("diffusion_model."): v for k, v in ckpt["state_dict"].items()
                 if k.startswith("diffusion_model.")}
        self.sampler.load_state_dict(state, strict=True)
        self.vae.eval().requires_grad_(False).to(DEVICE)
        self.sampler.eval().requires_grad_(False).to(DEVICE)
        self.stats = [x.to(DEVICE) for x in stats]
        self.amp = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
        self.info = dict(
            **info, vae_sha=vae_data["sha256"], source_revision=SOURCES[SOURCE]["revision"],
            task_family="diffusion_video_prediction", training_domain="Kinetics-600", resolution=128,
            sampler_dtype="bf16_autocast" if self.amp else "float32", vae_dtype="float32",
        )
        self.metadata = dict(
            rows=["pred_slow", "pred_fast", "still", "blank", "hold_slow", "hold_fast"],
            cols=["future_slow", "future_fast"], seeds=list(SEEDS), blank=list(BLANK), primary="mse",
            sampler="conditional DDIM, 50 steps, eta 0", history_frames=5, score_frames=4,
            generation_frames=12, target_space="RGB [0,1]", candidate_path="future_only",
            statistic="Mean of seed-wise costs before paired choices",
            noise="paired within seed across histories, VAE posterior and latent initialization",
            noise_control="same slow history with seed s versus seed s+1 modulo three",
        )

    def record(self, item):
        rgb = item["rgb"]
        if rgb.dtype != np.uint8 or rgb.shape != (2, 24, 256, 256, 3):
            raise ValueError("Unexpected speed data")
        if not np.array_equal(rgb[:, 7], rgb[:, 15]):
            raise ValueError("Inconsistent common frame")
        mask = torch.from_numpy(item["visible"]).to(DEVICE).float()[None, None]
        keep = F.interpolate(mask, (128, 128), mode="area")[0, 0] >= 0.5
        if not keep.any():
            raise ValueError("No valid pixels")
        fields = {}
        for x in rgb:
            seeds = [seed_for(x[7], n) for n in SEEDS]
            history = images(np.stack((
                x[3:8], x[11:16], np.repeat(x[7:8], 5, 0), np.full_like(x[3:8], BLANK),
            )))
            forecast = sample(self.vae, self.sampler, self.stats, history, seeds, self.amp)
            copies = history[:2, -2:].repeat(1, 2, 1, 1, 1)[None].expand(len(seeds), -1, -1, -1, -1, -1)
            y = images(np.stack((x[16:20], x[20:24])))
            metrics = per_seed_metrics(torch.cat((forecast, copies), dim=1), y, keep)
            fields.setdefault("derived_seeds", []).append(seeds)
            for key, result in metrics.items():
                fields.setdefault("per_seed_"+key, []).append(result.cpu().tolist())
                fields.setdefault(key, []).append(result.mean(0).cpu().tolist())
        return fields
