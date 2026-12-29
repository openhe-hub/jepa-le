"""Check a downloaded checkpoint against weights.json and build its scorer."""

import json
from pathlib import Path


from .prepare import REGISTRY, require


def checked_weights(root, key):
    spec = REGISTRY[key]
    folder = root / key
    info = json.loads((folder / "files.json").read_text())
    if any(info.get(k) != v for k, v in spec.items()):
        raise ValueError(f"Model registry disagrees with {key}")
    if info["files"].get(spec["file"]) != spec["sha256"]:
        raise ValueError(f"Missing {key} checkpoint digest")
    for name, digest in info["files"].items():
        if name != Path(name).name:
            raise ValueError("Unrecognized path in model manifest")
        require(folder / name, digest, spec["bytes"] if name == spec["file"] else None)
    return folder, dict(key=key, **info)


def load_scorer(task, key, root):
    if task == "kitchen" and key == "robojepa22m":
        from .kitchen import KitchenScorer
        return KitchenScorer(root)
    if task == "speed" and key == "vj21_2b":
        from .giant import GiantScorer
        return GiantScorer(root)
    if task == "speed" and key in ("mae_k400", "mae_ssv2"):
        from .videomae import PixelScorer
        return PixelScorer(*checked_weights(root, key))
    if task == "speed" and key == "v1l":
        from .vjepa import V1Scorer
        return V1Scorer(root)
    if task == "speed" and key == "dinof":
        from .foresight import ForesightScorer
        return ForesightScorer(*checked_weights(root, key))
    if task == "speed" and key == "dfot_k600":
        from .dfot import DiffusionScorer
        return DiffusionScorer(*checked_weights(root, key))
    if task == "speed" and key == "latentf":
        from .latent_forecast import LatentScorer
        return LatentScorer(*checked_weights(root, key))
    if task == "goal" and key in ("ijepa_h", "levjepa_l", "ok_lejepa", "ok_dino", "ok_ibot"):
        from .goal import GoalScorer
        return GoalScorer(*checked_weights(root, key))
    if task == "branches" and key in ("lewm_pt", "jepawm_pt", "dinowm_pt", "hjepa_pt", "intact_pt",
                                      "salt_pt", "lewam_pt", "flexi_pt", "epi_pt", "l2wm_pt"):
        from .branches import BranchScorer
        return BranchScorer(*checked_weights(root, key))
    raise ValueError(f"Unsupported model and task: {key}, {task}")
