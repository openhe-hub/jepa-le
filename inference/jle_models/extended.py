"""Recursion wrappers for V-JEPA 1 and the larger V-JEPA 2.1 ViT-G.

Both expose native prediction vectors in the corresponding target width.
No fitted map, dimension truncation or external task labels are needed.
"""

from torch.nn import functional as F

from .base import WEIGHTS, indices
from .video import Video

EXTRA = ("v1l", "vj21_2b")


def v1_input(x, ix, n):
    if x.ndim != 5 or x.shape[1] not in (2, 4, 8, 12):
        raise ValueError("V-JEPA 1 requires whole two-frame intervals")
    frames = x.shape[1]
    if ix is None:
        ix = indices(len(x), 0, frames // 2, n)
    if ix.ndim != 2 or ix.shape[0] != len(x) or ix.min() < 0 or ix.max() >= n * (frames // 2):
        raise ValueError("a padded interval was requested")
    # Keep the fixed 16-frame position grid. The V-JEPA 1 encoder drops
    # all unselected tokens, including the padded suffix, before attention.
    return F.pad(x.transpose(1, 2), (0, 0, 0, 0, 0, 16 - frames)), ix


class FirstGeneration:
    key, native = "v1l", True

    def __init__(self, root):
        from .vjepa import V1Scorer
        model = V1Scorer(root)
        self.info = model.info
        self.model, self.target, self.head = model.model, model.target, model.predictor
        self.width, self.grid, self.size = model.a.width, model.a.grid, model.a.size

    def encode(self, x, net, ix):
        clip, select = v1_input(x, ix, self.grid ** 2)
        return net(clip, select)

    def predictor(self, z, ix, target, mask_index):
        if mask_index != 0:
            raise ValueError("unexpected mask index")
        return self.head(z, None, ix, target, mask_index=0)


class ExtendedVideo(Video):
    def __init__(self, key):
        root = WEIGHTS
        if key == "v1l":
            self.a = FirstGeneration(root)
        elif key == "vj21_2b":
            from .giant import GiantScorer
            scorer = GiantScorer(root)
            self.a = scorer.a
            self.a.info, self.a.key, self.a.native = scorer.info, key, True
            if self.a.width != 1664:
                raise ValueError("expected ViT-G, not ViT-g")
        else:
            raise ValueError(key)
        self.n = self.a.grid ** 2
