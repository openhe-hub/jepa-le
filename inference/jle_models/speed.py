"""Cadence pairs. Which continuation does a prediction prefer when only earlier frames differ?"""


import numpy as np
import torch
import torch.nn.functional as F

from .base import mask_for
from .fair import layer

H = {"slow": slice(0, 8), "fast": slice(8, 16)}
C = {"slow": slice(16, 20), "fast": slice(20, 24)}
ROWS = ["pred_slow", "pred_fast", "still", "blank", "hold_slow", "hold_fast", "hold_future"]
COLS = ["slow>slow", "slow>fast", "fast>slow", "fast>fast", "future_slow", "future_fast"]
# The Gram also holds the two predictions before layer norm, the space the L1 loss works in.
GRAM = ROWS + COLS + ["raw_pred_slow", "raw_pred_fast"]


@torch.inference_mode()
def record(s, rgb, visible):
    assert rgb.dtype == np.uint8 and rgb.shape == (2, 24, 256, 256, 3)
    valid = mask_for(visible, s.a.grid)
    keep = valid.repeat(2)
    out = dict(cos=[], l1=[], gram=[])
    for x in rgb:
        last = x[7]
        past = np.stack([x[H["slow"]], x[H["fast"]], np.repeat(last[None], 8, 0)])
        pred = s.predict(past)
        rows = dict(pred_slow=pred[0], pred_fast=pred[1], still=pred[2], blank=s.blank[0])
        clips = [np.concatenate([x[H[h]], x[C[c]]]) for h in ("slow", "fast") for c in ("slow", "fast")]
        clips += [np.concatenate([x[H[h]], x[H[h]][[6, 7, 6, 7]]]) for h in ("slow", "fast")]
        z = s.encode(np.stack(clips), "clip")
        cols = dict(zip(COLS[:4], z[:4]))
        rows["hold_slow"], rows["hold_fast"] = z[4], z[5]
        f = s.encode(
            np.stack(
                [
                    np.concatenate([x[H["slow"]], x[C[c]]])
                    for c in ("slow", "fast")
                ]
                + [np.concatenate([x[H["slow"]], x[[6, 7, 6, 7]]])]
            ),
            "future",
        )
        cols["future_slow"], cols["future_fast"], rows["hold_future"] = f[0], f[1], f[2]
        raw = torch.stack([rows[k] for k in ROWS])[:, keep].double()
        tgt = torch.stack([cols[k] for k in COLS])[:, keep].double()
        l1 = torch.stack([(raw - t[None]).abs().mean((-1, -2)) for t in tgt], 1)
        normed = layer(raw, s.a.width).double()
        # Inner products of every row and column, so differences between them can be compared later.
        flat = torch.cat([normed, tgt, raw[:2]]).flatten(1)
        assert len(flat) == len(GRAM)
        out["gram"].append((flat @ flat.T / flat.shape[1]).cpu().numpy().tolist())
        u = F.normalize(normed, dim=-1)
        v = F.normalize(tgt, dim=-1)
        cos = torch.einsum("rnd,cnd->rc", u, v) / u.shape[1]
        out["l1"].append(l1.cpu().numpy().tolist())
        out["cos"].append(cos.cpu().numpy().tolist())
    assert np.isfinite(out["l1"]).all() and np.isfinite(out["cos"]).all() and np.isfinite(out["gram"]).all()
    return out
