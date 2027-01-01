"""DINO-Foresight forecasts from one static frame, scored on the candidates of a cadence window.

The static frame is the last observed frame of the window itself (`still`), of the other window of the
same recording (`other_window`), or of a window of another recording of the same source (`donor_0..2`).
Costs of every reference refer to the candidates of the scored window.

The donor list is a JSON object: {name: [donors of window 0, donors of window 1]}. Each list holds three
pairs [name, window] or is empty. Names are file names without extension, or public record IDs if
records.csv of the dataset is given. Files without an entry only supply donor frames.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .archive import Archive
from .base import DEVICE, WEIGHTS
from .foresight import rollout, score
from .registry import load_scorer

ROWS = ["still", "other_window", "donor_0", "donor_1", "donor_2"]
COLS = ["future_slow", "future_fast"]


def observations(archive, files, donors):
    last, masks, prints = {}, {}, {}
    used = set(donors) | {v for choices in donors.values() for pairs in choices for v, _ in pairs}
    if not used <= files.keys():
        raise ValueError(f"Not in the archive: {sorted(used - files.keys())[:5]}")
    for uid in sorted(used):
        item = archive.load(files[uid])
        if sorted(item) != ["rgb", "visible"]:
            raise ValueError("Unexpected input")
        x, mask = item["rgb"], item["visible"]
        if x.dtype != np.uint8 or x.shape != (2, 24, 256, 256, 3) or not np.array_equal(x[:, 7], x[:, 15]):
            raise ValueError("Invalid last frames")
        if mask.shape != (16, 16) or mask.dtype != bool or not mask.any():
            raise ValueError("Invalid visibility mask")
        masks[uid] = mask
        for i in range(2):
            last[uid, i] = x[i, 7].copy()
            prints[uid, i] = sha256(last[uid, i].tobytes()).hexdigest()
    for uid, choices in donors.items():
        if not isinstance(choices, list) or len(choices) != 2:
            raise ValueError("Two donor lists per recording required")
        for i, pairs in enumerate(choices):
            if len(pairs) not in (0, 3):
                raise ValueError("Require exactly three donors or none")
            seen, frames = {uid}, {prints[uid, i]}
            for v, j in pairs:
                if v in seen or type(j) != int or j not in (0, 1):
                    raise ValueError("Invalid donor")
                if not np.array_equal(masks[v], masks[uid]) or prints[v, j] in frames:
                    raise ValueError("Different visibility or duplicate last image")
                seen.add(v)
                frames.add(prints[v, j])
    return last, masks


def predict(net, last):
    """Match the 8-image encoder and three-history predictor batches of the cadence task."""
    cache = {}
    keys = sorted(last)
    for start in range(0, len(keys), 3):
        batch = keys[start:start+3]
        padded = batch + [batch[-1]] * (8 - len(batch))
        z = net.encode(np.stack([last[k] for k in padded]))[:3]
        states = rollout(net, z[:, None].expand(-1, 4, -1, -1, -1)).cpu()
        cache.update(zip(batch, states))
    return cache


def costs(net, futures, mask, features):
    valid = F.interpolate(torch.from_numpy(mask).to(DEVICE).float()[None, None],
                          (16, 32), mode="area").flatten() >= 0.5
    encoded = net.encode(futures)
    candidates = encoded.reshape(2, 4, *encoded.shape[1:])
    return {prefix + "smooth_l1": score(features[:, :k], candidates[:, :k], valid)["smooth_l1"]
            for prefix, k in (("", 4), ("next_", 1))}


def evaluate(net, rgb, mask, uid, donors, cache):
    result = {}
    for i, pairs in enumerate(donors):
        keys = [(uid, i), (uid, 1-i)] + [tuple(p) for p in pairs]
        features = torch.stack([cache[k] for k in keys]).to(DEVICE)
        for name, values in costs(net, rgb[i, 16:], mask, features).items():
            result.setdefault(name, []).append(values)
    return result


@torch.inference_mode()
def run(path, donors, records=None):
    archive = Archive(path)
    digests = {n: archive.sha256(n) for n in archive.files}
    files = {n: n for n in digests}
    if records:
        with Path(records).open(newline="") as f:
            public = {r["speed_sha256"]: r["record"] for r in csv.DictReader(f)}
        if not set(digests.values()) <= public.keys():
            raise ValueError("Input not listed in records.csv")
        files = {public[h]: n for n, h in digests.items()}
    donors = {u: v for u, v in json.loads(Path(donors).read_text()).items() if u in files}
    if not donors:
        raise ValueError("No input has an entry in the donor list. Record IDs need --records records.csv")
    last, masks = observations(archive, files, donors)
    s = load_scorer("speed", "dinof", WEIGHTS)
    info = dict(s.info, rows=ROWS, cols=COLS, primary="smooth_l1", score_frames=4, native_frames=1,
                candidate_path="future_only", target_space=s.metadata["target_space"])
    cache = predict(s.net, last)
    return info, {u: dict(input_sha256=digests[files[u]],
                          **evaluate(s.net, archive.load(files[u])["rgb"], masks[u], u, donors[u], cache))
                  for u in sorted(donors)}
