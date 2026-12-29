"""Two-step prediction with two encodings of the endpoint.

The four observed frames predict both steps. Only the restart from the real state receives the next
four frames. No prediction receives the endpoint.
"""
import numpy as np
import torch

from .base import indices, mask_for, tensorize
from .video import gram
from .fair import layer


def forecast(video, prefix):
    """Forecast in model units. Restrict all inputs to a maximum of eight frames."""
    if len(prefix) != 8:
        raise ValueError("expected the first two blocks only")
    a = video.a
    x = tensorize(np.ascontiguousarray(prefix[None, :4]), a.size)
    z, ix = video.context(x, 2)
    i4 = indices(1, 0, 4, video.n)
    step = video.ahead(z, ix, 2, 4)
    guesses = {
        "jump": video.ahead(z, ix, 4, 6),
        "fed": video.ahead(torch.cat([z, step.to(z.dtype)], 1), i4, 4, 6),
        "fed_normed": video.ahead(torch.cat([z, layer(step, a.width).to(z.dtype)], 1), i4, 4, 6),
    }
    # Only the restart has access to the measured midpoint.
    given, gi = video.context(tensorize(np.ascontiguousarray(prefix[None]), a.size), 4)
    guesses["given"] = video.ahead(given, gi, 4, 6)
    guesses["step"] = step
    return guesses


def isolated(video, endpoints, prefix=None):
    """Preserve the native slot indices. Mask the prefix before attention."""
    n, a = len(endpoints), video.a
    if prefix is None:
        prefix = np.zeros((n, 8) + endpoints.shape[2:], dtype=endpoints.dtype)
    x = tensorize(np.concatenate([prefix, endpoints], 1), a.size)
    z = a.encode(x, a.target, indices(n, 4, 6, video.n))
    return layer(z, a.width)


def read(video, clip, visible, audit=False):
    if clip.dtype != np.uint8 or clip.shape != (12, 256, 256, 3):
        raise ValueError("expected one 4 + 4 + 4 window")
    guesses = forecast(video, clip[:8])
    keep = mask_for(visible, video.a.grid).repeat(2)
    raw = {}
    for k, y in guesses.items():
        raw["clip:" + k] = layer(y[0], video.a.width)[keep]
        raw["clip:" + k + "_raw"] = y[0][keep]
    # The first path duplicates the first study's target encoder and copy slots.
    hold = clip[[0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3]]
    t = video.target(np.stack([clip, hold]))
    raw["clip:t1"] = t[0, 2:4].flatten(0, 1)[keep]
    raw["clip:t2"] = t[0, 4:6].flatten(0, 1)[keep]
    raw["clip:hold1"] = t[1, 2:4].flatten(0, 1)[keep]
    raw["clip:hold2"] = t[1, 4:6].flatten(0, 1)[keep]
    out = dict(flat=gram(raw))
    # Same four predictions against an endpoint independent of both the first
    # observation and the intermediate one. Include a copy allowed to see the
    # same midpoint as the restart, in addition to the original copy.
    endpoint = np.stack([clip[8:], hold[8:], clip[[6, 7, 6, 7]]])
    y = isolated(video, endpoint)
    exact = {"clip:" + k: raw["clip:" + k] for k in ("jump", "fed", "fed_normed", "given")}
    exact.update({"clip:t2": y[0][keep], "clip:hold2": y[1][keep], "clip:copy_given": y[2][keep]})
    out["isolated"] = gram(exact)
    if audit:
        old = video.ladder(clip[None], visible, ["clip"])["flat"]
        if raw.keys() != dict.fromkeys(old["names"]).keys() or old["names"] != out["flat"]["names"]:
            raise ValueError("incompatible pilot ordering")
        np.testing.assert_allclose(old["gram"], out["flat"]["gram"], atol=1e-6, rtol=1e-5)
        changed = clip.copy()
        changed[8:] = 255 - changed[8:]
        test = forecast(video, changed[:8])
        for k in guesses:
            torch.testing.assert_close(guesses[k], test[k], atol=1e-6, rtol=1e-5)
        new_target = video.target(np.stack([changed, hold]))[0, 4:6]
        if torch.allclose(t[0, 4:6], new_target, atol=1e-6, rtol=1e-5):
            raise ValueError("ineffective endpoint control")
        changed[4:8] = 255 - changed[4:8]
        test = forecast(video, changed[:8])
        for k in ("jump", "fed", "fed_normed", "step"):
            torch.testing.assert_close(guesses[k], test[k], atol=1e-6, rtol=1e-5)
        if torch.allclose(guesses["given"], test["given"], atol=1e-6, rtol=1e-5):
            raise ValueError("restart failed to respond to an altered midpoint")
        # Replace all zero-padded prefix frames and require identical targets.
        alternate = isolated(video, endpoint, np.full((3, 8, 256, 256, 3), 255, dtype=np.uint8))
        torch.testing.assert_close(y, alternate, atol=1e-6, rtol=1e-5)
        out["audit"] = dict(endpoint_inversion=True, midpoint_inversion=True, isolated_prefix=True,
                            max_pilot_gap=float(np.max(np.abs(np.subtract(old["gram"], out["flat"]["gram"])))))
    return out
