"""Distances between every two frames of one recording, from frozen token features."""

import torch
import torch.nn.functional as F

KINDS = ("l2", "l1", "flat", "token", "pooled")


def matrices(z):
    """z: [frames, tokens, width]. Every output is a distance, larger = farther apart."""
    x = z.double()
    n, tokens = x.shape[:2]
    flat = x.flatten(1)
    unit = F.normalize(x, dim=-1)
    mean = F.normalize(x.mean(1), dim=-1)
    whole = F.normalize(flat, dim=-1)
    out = dict(
        # Mean squared difference over aligned tokens, the cost JEPA-WMs planners minimise.
        l2=torch.stack([(flat[i : i + 1] - flat).square().mean(1) for i in range(n)]),
        # Mean absolute difference, the V-JEPA 2-AC energy.
        l1=torch.stack([(flat[i : i + 1] - flat).abs().mean(1) for i in range(n)]),
        flat=1 - whole @ whole.T,
        token=1 - torch.einsum("ind,jnd->ij", unit, unit) / tokens,
        pooled=1 - mean @ mean.T,
    )
    assert all(v.shape == (n, n) and v.isfinite().all() for v in out.values())
    return {k: v.cpu().numpy().tolist() for k, v in out.items()}
