"""Change maps of the other seven predictors: where a forecast differs from the last observed frames.

Reference: the last two observed frames repeated, frames 6, 7, 6, 7, passed through the target path of the
model. Every map is measured against this reference, also the map of `last`, whose forecast starts from
frame 7 repeated. `last` is therefore not zero where frames 6 and 7 differ.

Conditions: `prediction` from the ordered history, `last` from the last frame repeated, `shuffled` from the
history in the order 4 5 2 3 0 1 6 7 (only models that read all eight frames), `observed` the real frames
4-7 and `truth` the real frames 8-11. The distance per token or pixel is the one of the cadence score:
1 - cosine for V-JEPA, smooth L1 for DINO-Foresight, otherwise the mean squared error.

Each map is [window][17]. Entry 0 is the mean over the whole visible frame, entries 1 to 16 are the cells of
the 4 x 4 layout in row-major order. This is the layout of `location.py`. Cells without a visible unit are 0.
"""

import numpy as np
import torch
import torch.nn.functional as F

from . import dfot, foresight, videomae
from .base import DEVICE, WEIGHTS, mask_for, tensorize
from .location import MODES, forecast, tokens
from .registry import load_scorer

REFERENCE = [6, 7, 6, 7]
SHUFFLE = [4, 5, 2, 3, 0, 1, 6, 7]
LAYOUT = "[window][0 = whole frame, 1 to 16 = 4 x 4 cells in row-major order]"


def share(n):
    """Overlap of n equal units with 4 equal cells, in units."""
    lo, hi = np.arange(n), np.arange(n) + 1
    edge = np.arange(5) * n / 4
    m = np.clip(np.minimum(hi, edge[1:, None]) - np.maximum(lo, edge[:-1, None]), 0, None)
    np.testing.assert_allclose(m.sum(0), 1, atol=1e-12)
    return torch.from_numpy(m).to(DEVICE).double()


def pool(delta, valid):
    """[n, time, h, w] unit distances and [h, w] mask. Whole-frame mean, then 16 cells.

    A unit that straddles two cells, as in a 14 x 14 grid, is split by overlap area.
    """
    x = delta.double().mean(1)
    m = valid.double()
    a, b = share(m.shape[0]), share(m.shape[1])
    den = a @ m @ b.T
    cells = torch.where(den > 0, (a @ (x * m) @ b.T) / den.clamp_min(1e-12), torch.zeros_like(den))
    whole = (x * m).sum((1, 2)) / m.sum()
    return torch.cat([whole[:, None], cells.flatten(1)], 1)


def one_minus_cos(x, y):
    return 1 - (F.normalize(x.double(), dim=-1) * F.normalize(y.double(), dim=-1)).sum(-1)


def unpack(maps):
    return {k: v.cpu().tolist() for k, v in maps.items()}


def area_mask(visible, shape):
    m = torch.from_numpy(visible).to(DEVICE).float()[None, None]
    return F.interpolate(m, shape, mode="area")[0, 0] >= 0.5


class Native:
    """V-JEPA. Target tokens with layer norm."""
    about = dict(distance="1-cosine", alternative_distance=None)

    def __init__(self, scorer):
        self.s = scorer

    def maps(self, rgb, visible):
        s, g = self.s, self.s.a.grid
        valid = mask_for(visible, g)
        h = np.ascontiguousarray(rgb[:, :8])
        z = forecast(s, h)
        x = np.concatenate([h[:, REFERENCE], h[:, 4:], rgb[:, 8:12]])
        x = np.concatenate([np.zeros_like(x).repeat(2, axis=1), x], axis=1)
        ref, z["observed"], z["truth"] = s.encode(x, "future").chunk(3)
        base, out = tokens(ref), {}
        for k in MODES:
            d = 1 - (base * tokens(z[k])).sum(-1)
            out[k] = pool(d.reshape(2, 2, g, g), valid.reshape(g, g))
        return dict(activity=unpack(out), valid_units=int(valid.sum()))


class Masked:
    """VideoMAE. Normalized pixel tubelets."""
    about = dict(distance="mse", alternative_distance="1-cosine")
    names = ("prediction", "last", "shuffled", "observed", "truth")

    def __init__(self, scorer):
        self.s = scorer

    def maps(self, rgb, visible):
        valid = mask_for(visible, 14).reshape(14, 14)
        h = rgb[:, :8]
        x = tensorize(np.ascontiguousarray(np.concatenate([h, np.repeat(h[:, 7:], 8, 1), h[:, SHUFFLE]])), 224)
        y = videomae.complete(self.s.model, x)
        t = videomae.labels(tensorize(np.ascontiguousarray(np.concatenate(
            [h[:, REFERENCE], h[:, 4:], rgb[:, 8:12]])), 224))
        ref, seen, real = t.chunk(3)
        z = dict(zip(self.names, (*y.chunk(3), seen, real)))
        shape = (2, 2, 14, 14)
        a = {k: pool((v.double() - ref.double()).square().mean(-1).reshape(shape), valid) for k, v in z.items()}
        b = {k: pool(one_minus_cos(v, ref).reshape(shape), valid) for k, v in z.items()}
        return dict(activity=unpack(a), alternative=unpack(b), valid_units=int(valid.sum()))


class Foresight:
    """DINO-Foresight. PCA features, four-step rollout."""
    about = dict(distance="smooth_l1", alternative_distance="1-cosine")
    names = ("prediction", "last", "observed", "truth")

    def __init__(self, scorer):
        self.s = scorer

    def maps(self, rgb, visible):
        net, valid = self.s.net, area_mask(visible, (16, 32))
        z = net.encode(rgb[:, 4:12].reshape(16, 256, 256, 3)).reshape(2, 8, 16, 32, 1152)
        past, real = z[:, :4], z[:, 4:]
        ref = past[:, [2, 3, 2, 3]]
        # One window at a time, so that the batch does not contain the other recording window.
        y = torch.stack([foresight.rollout(net, torch.stack([p, p[-1:].expand(4, -1, -1, -1)])) for p in past], 1)
        rows = dict(zip(self.names, (y[0], y[1], past, real)))
        a = {k: pool(F.smooth_l1_loss(v.double(), ref.double(), reduction="none", beta=0.1).mean(-1), valid)
             for k, v in rows.items()}
        b = {k: pool(one_minus_cos(v, ref), valid) for k, v in rows.items()}
        return dict(activity=unpack(a), alternative=unpack(b), valid_units=int(valid.sum()))


class Sampled:
    """Stochastic models: one map per seed, then the mean map over the three cadence seeds.

    `per_seed` holds [window][seed][17] for the two forecasts.
    """
    names = ("prediction", "last", "observed", "truth")

    def __init__(self, scorer):
        self.s = scorer

    def maps(self, rgb, visible):
        kinds = ("activity", "alternative")
        out = {k: {m: [] for m in self.names} for k in kinds}
        per = {k: {m: [] for m in self.names[:2]} for k in kinds}
        seeds = []
        for x in rgb:
            seeds.append([dfot.seed_for(x[7], n) for n in dfot.SEEDS])
            for kind, rows in zip(kinds, self.window(x, visible, seeds[-1])):
                for m, v in rows.items():
                    if m in per[kind]:
                        per[kind][m].append(v.cpu().tolist())
                    out[kind][m].append(v.mean(0).cpu().tolist())
        return dict(**out, per_seed=per, derived_seeds=seeds, valid_units=self.units)


class Diffusion(Sampled):
    """DFoT. RGB pixels in [0, 1]."""
    about = dict(distance="mse", alternative_distance="l1", seeds=list(dfot.SEEDS))

    def window(self, x, visible, seeds):
        s, valid = self.s, area_mask(visible, (128, 128))
        self.units = int(valid.sum())
        history = dfot.images(np.stack([x[3:8], np.repeat(x[7:8], 5, 0)]))
        y = dfot.sample(s.vae, s.sampler, s.stats, history, seeds, s.amp)
        fixed = dfot.images(np.stack([x[REFERENCE], x[4:8], x[8:12]])).double()
        ref = fixed[0]
        rows = dict(prediction=y[:, 0], last=y[:, 1], observed=fixed[1:2], truth=fixed[2:3])
        return ({k: pool((v.double() - ref).square().mean(2), valid) for k, v in rows.items()},
                {k: pool((v.double() - ref).abs().mean(2), valid) for k, v in rows.items()})


class Latent(Sampled):
    """Latent-Foresight. Decoded normalized DINOv2 features, four-step rollout."""
    about = dict(distance="mse", alternative_distance="1-cosine", seeds=list(dfot.SEEDS))

    def window(self, x, visible, seeds):
        net, valid = self.s.net, area_mask(visible, (16, 32))
        self.units = int(valid.sum())
        z = net.normalized(x[4:12])
        past, real = z[:4], z[4:]
        y = net.forecast(torch.stack([past, past[-1:].expand(4, -1, -1)]), seeds)
        ref = past[[2, 3, 2, 3]].double()
        rows = dict(prediction=y[:, 0], last=y[:, 1], observed=past[None], truth=real[None])
        shape = (-1, 4, 16, 32)
        a, b = {}, {}
        for k, v in rows.items():
            a[k] = torch.cat([pool((w.double() - ref).square().mean(-1).reshape(shape), valid) for w in v])
            b[k] = torch.cat([pool(one_minus_cos(w, ref).reshape(shape), valid) for w in v])
        return a, b


KINDS = dict(v1l=Native, vj21_2b=Native, mae_k400=Masked, mae_ssv2=Masked, dinof=Foresight, dfot_k600=Diffusion,
             latentf=Latent)


def scorer(key):
    """Return the description of the run and a function from one input to its maps."""
    s = load_scorer("speed", key, WEIGHTS)
    model = KINDS[key](s)
    info = dict(s.info, **model.about, reference_frames=REFERENCE, map_layout=LAYOUT)

    def record(item):
        rgb, visible = item["rgb"], item["visible"]
        if rgb.shape != (2, 16, 256, 256, 3) or rgb.dtype != np.uint8 or visible.shape != (16, 16) or not visible.any():
            raise ValueError("Bad trajectory input")
        return model.maps(rgb, visible)
    return info, record
