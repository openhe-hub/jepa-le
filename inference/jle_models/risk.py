"""Event risk from action prefixes, read from the nearest neighbours of a forecast.

Input: one NPZ per starting state, at least two, with exactly these arrays.

    rgb      uint8 (224, 224, 3)   initial image, native PushT render
    actions  float (101, 45, 2)    commands of 101 recorded sequences from that state, one per frame,
                                   relative target position, 1 = 100 simulator units

Sequences 0..49 are the support set, 50..100 the queries. Outcomes do not enter. For each prefix length
the output lists, per query, the ten nearest support sequences under these distances:

    prediction  forecast from the initial image and the prefix
    other       same prefix, initial image of the next file in name order, the last file takes the first
    reversed    forecast with the five-command blocks of the prefix in reverse order
    actions     raw commands
    block_sums  commands summed in blocks of five

and under five summaries of the commands alone. The first three integrate the pusher controller without
contact:

    pusher_last5  pusher_final  pusher_path   last five positions, final position, whole path
    net_command   command_path                sum of the commands, cumulative sums

`brier` turns neighbours and recorded outcomes into the score of the paper.
"""
import numpy as np
import torch

from .archive import Archive
from .base import DEVICE, WEIGHTS
from .registry import load_scorer

KEYS = ("lewm_pt", "intact_pt", "salt_pt", "hjepa_pt", "lewam_pt", "flexi_pt", "epi_pt", "l2wm_pt")
PREFIX = (5, 15, 30, 45)
SUPPORT, QUERIES, K = 50, 51, 10


def nearest(z):
    """Queries search the support sequences only."""
    z = z.flatten(1).double()
    if len(z) != SUPPORT + QUERIES or not torch.isfinite(z).all():
        raise ValueError("Invalid prefix features")
    d = torch.cdist(z[SUPPORT:], z[:SUPPORT], compute_mode="donot_use_mm_for_euclid_dist")
    return torch.argsort(d, dim=-1, stable=True)[:, :K].cpu().tolist()


def pusher(actions):
    """Integrate the position controller from a common origin. Equal starting states cancel in the distance."""
    x = np.zeros((len(actions), 2))
    v = np.zeros_like(x)
    path = []
    for s in range(actions.shape[1]):
        goal = x + 100. * actions[:, s]
        for _ in range(10):
            v += (100 * (goal - x) - 20 * v) * .01
            x += v * .01
        path.append(x.copy())
    return np.stack(path, axis=1)


def summaries(actions):
    """Neighbours under five summaries of the commands, without a model."""
    def near(z):
        z = z.reshape(len(z), -1)
        d = np.square(z[SUPPORT:, None] - z[None, :SUPPORT]).sum(-1)
        return np.argsort(d, axis=-1, kind="stable")[:, :K].tolist()

    a = np.asarray(actions, dtype=float)
    path = pusher(a)
    return {str(t): dict(
        pusher_last5=near(path[:, t-5:t]), pusher_final=near(path[:, t-1]), pusher_path=near(path[:, :t]),
        net_command=near(a[:, :t].sum(1)), command_path=near(np.cumsum(a[:, :t], 1))) for t in PREFIX}


def evaluate(net, acts, initial, other, control):
    n = len(acts)

    def run(z, u):
        return net.predict({"visual": z.expand(n, -1)}, u)["visual"]

    if n != SUPPORT + QUERIES or tuple(acts.shape[1:]) != (45, 2) or not torch.isfinite(acts).all():
        raise ValueError("Bad action trajectories")
    z = run(initial, acts)
    if z.shape[:2] != (n, 9):
        raise ValueError(z.shape)
    if control:    # later commands must not change earlier forecasts
        test = acts.clone()
        test[:, 15:] *= -1
        audit = run(initial, test)
        torch.testing.assert_close(audit[:, :3], z[:, :3], rtol=1e-5, atol=1e-6)
        if torch.allclose(audit[:, -1], z[:, -1]):
            raise ValueError("Commands had no effect")
    shifted = run(other, acts)
    out = {}
    for t in PREFIX:
        h = t // 5
        recent = acts[:, :t]
        block = recent.reshape(n, h, 5, 2)
        reverse = run(initial, block.flip(1).reshape(n, t, 2))[:, -1] if h > 1 else z[:, 0]
        out[str(t)] = {name: nearest(u) for name, u in dict(
            actions=recent, block_sums=block.sum(2), prediction=z[:, h-1], reversed=reverse,
            other=shifted[:, h-1]).items()}
    return out


@torch.inference_mode()
def run(path, key):
    if key not in KEYS:
        raise SystemExit(f"{key} was not evaluated on risk")
    archive = Archive(path)
    names = list(archive.files)
    if len(names) < 2:
        raise ValueError("At least two starting states required")
    s = load_scorer("branches", key, WEIGHTS)
    frames = []
    for name in names:
        item = archive.load(name)
        if sorted(item) != ["actions", "rgb"] or item["rgb"].shape != (224, 224, 3):
            raise ValueError("Invalid keys or observation format")
        frames.append(item["rgb"])
    im = np.stack(frames)
    z = torch.cat([s.net.encode(im[i:i+32], None)["visual"] for i in range(0, len(im), 32)])
    torch.testing.assert_close(z[:1], s.net.encode(im[:1], None)["visual"], rtol=1e-3, atol=1e-4)
    examples = {}
    for i, name in enumerate(names):
        actions = archive.load(name)["actions"]
        j = (i + 1) % len(names)
        nn = evaluate(s.net, torch.from_numpy(actions).to(DEVICE).float(), z[i], z[j], i == 0)
        for t, more in summaries(actions).items():
            nn[t].update(more)
        examples[name] = dict(input_sha256=archive.sha256(name), other=names[j], nn=nn)
    return dict(s.info, prefix=list(PREFIX), support=SUPPORT, queries=QUERIES, k=K, observed=[0]), examples


def brier(events, neighbours=None):
    """Mean Brier score per starting state. Average over states for the value in the paper.

    events: bool (states, 101), whether each recorded sequence shows the event. The paper asks whether the
    object has moved at least 8 simulator units from its start after 30 commands.
    neighbours: int (states, 51, 10) from one distance and prefix, or None for the support frequency.
    """
    y = np.asarray(events)
    if y.ndim != 2 or y.shape[1] != SUPPORT + QUERIES or y.dtype != bool:
        raise ValueError("Wrong outcomes")
    q = y[:, SUPPORT:]
    if neighbours is None:
        p = np.repeat((y[:, :SUPPORT].sum(1, keepdims=True) + .5) / (SUPPORT + 1), QUERIES, axis=1)
    else:
        ix = np.asarray(neighbours)
        if ix.shape != (len(y), QUERIES, K) or ix.dtype.kind not in "iu" or ix.min() < 0 or ix.max() >= SUPPORT:
            raise ValueError("Wrong neighbourhood")
        if (np.diff(np.sort(ix, axis=-1), axis=-1) == 0).any():
            raise ValueError("Duplicate neighbour")
        p = (y[np.arange(len(y))[:, None, None], ix].sum(-1) + .5) / (K + 1)
    return ((q - p)**2).mean(1)
