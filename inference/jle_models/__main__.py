"""Run one evaluated checkpoint on a released input archive and write its raw scores.

    python3 -m jle_models prepare KEY [KEY ...]          # pinned weights and model definitions, needs network
    python3 -m jle_models TASK KEY ARCHIVE.zip OUT.json  # offline, one GPU

TASK is cadence, location, location_levels, reuse, images, pusht, pusht_plans, pusht_state, tworoom, kitchen,
reference or risk. See README.md for the archives, the keys and the relation to the score tables.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

NATIVE = ("v2l", "v2g", "v21g")
LOW = "v21g_256"                # the v21g checkpoint at its 256-pixel input size
WHOLE = ("reference", "risk")   # these tasks relate the inputs of an archive to each other
BASE = NATIVE + ("v21b", "v21l", "dino")
LARGE = ("v1l", "vj21_2b")
# Pinned model definitions and extra files each checkpoint needs.
SOURCE = dict(v1l="jepa", lewm="stable-worldmodel", epi="stable-worldmodel", dinowm="jepa-wms", jepawm="jepa-wms",
              hjepa="H-JEPA", intact="INTACT-JEPA", salt="SALT", lewam="lewam", flexi="FlexiWorld", l2wm="l2wm",
              dinof="DINO-Foresight", latentf="Latent-Foresight", dfot_k600="diffusion-forcing-transformer",
              levjepa_l="LeVJEPA-1.5-Large", robojepa22m="robo_jepa")
ALSO = dict(dinowm_pt=["dinov2_official"], jepawm_pt=["dinov2_official"], hjepa_pt=["hjepa_stats"], dfot_k600=["dfot_vae"],
            robojepa22m=["vj21_2b"])


def prepare(keys):
    from .prepare import REGISTRY, prepare as weights
    from .source import prepare_source
    root = Path(os.environ.get("JLE_WEIGHTS", "weights"))
    for key in keys:
        if key in BASE + (LOW,):
            raise SystemExit("Download this checkpoint from the address in base_weights.json. See README.md.")
        name = key if key in SOURCE else key.rsplit("_", 1)[0]
        sources = [SOURCE[name]] if name in SOURCE else []
        if key in ("dinof", "latentf", "dinowm_pt", "jepawm_pt"):
            sources.append("dinov2")
        for s in sources:
            prepare_source(root, s)
        if key == "lewm_rooms":
            from .rooms import prepare as room
            room()
            continue
        for k in [key, *ALSO.get(key, [])]:
            if k not in REGISTRY:
                raise SystemExit(f"Unknown checkpoint {k}")
            weights(k, root)


def build(task, key, archive=None, any_archive=False):
    """Return a function from one input to its raw scores. For pusht_state it also takes the identifier."""
    from .base import WEIGHTS, Adapter
    from .registry import load_scorer
    if task in ("cadence", "location") and key in NATIVE + (LOW,):
        from . import location, speed
        from .fair import Scorer
        from .low_resolution import LowScorer
        s = LowScorer() if key == LOW else Scorer(key)
        if task == "cadence":
            info = dict(s.a.info, rows=speed.ROWS, cols=speed.COLS, primary="cos")
            return info, lambda x: speed.record(s, x["rgb"], x["visible"])
        return s.a.info, lambda x: location.record(s, x)
    if task == "location":
        from . import location_maps
        if key in location_maps.KINDS:
            return location_maps.scorer(key)
    if task == "cadence":
        s = load_scorer("speed", key, WEIGHTS)
        return dict(s.info, **s.metadata), s.record
    if task == "location_levels" and key == "v21g":
        from .fair import Scorer
        from .location_levels import map_record
        s = Scorer(key)
        return s.a.info, lambda x: map_record(s, x)
    if task == "reuse" and key in NATIVE + LARGE:
        from . import reuse
        from .extended import ExtendedVideo
        from .video import Video
        v = Video(key) if key in NATIVE else ExtendedVideo(key)
        return v.a.info, lambda x: dict(ladder=[reuse.read(v, w[4:], x["visible"]) for w in x["rgb"]])
    if task == "images" and key in BASE + LARGE:
        from .extended import ExtendedVideo
        from .pairs import matrices
        from .stills import features
        a = ExtendedVideo(key).a if key in LARGE else Adapter(key)
        return a.info, lambda x: matrices(features(a, x["rgb"].reshape(-1, 256, 256, 3), x["visible"]))
    if task == "images":
        s = load_scorer("goal", key, WEIGHTS)
        return dict(s.info, **s.metadata), s.record
    if task == "pusht":
        s = load_scorer("branches", key, WEIGHTS)
        return dict(s.info, **s.metadata), s.record
    if task == "pusht_plans":
        from .plans import Plans
        s = Plans(load_scorer("branches", key, WEIGHTS))
        return dict(s.info, **s.metadata), s.record
    if task == "pusht_state" and key in ("dinowm_pt", "jepawm_pt"):
        from .plans import Starts, State
        starts = Starts(archive, any_archive)
        s = State(load_scorer("branches", key, WEIGHTS), starts)
        return dict(s.info, **s.metadata), s.record
    if task == "tworoom":
        from . import rooms
        from .room_extra import make_extra
        s = rooms.scorer() if key == rooms.KEY else make_extra(key)
        return s.info, lambda x: rooms.measure(s, x, False)
    if task == "kitchen":
        s = load_scorer("kitchen", key, WEIGHTS)
        return dict(s.info, **s.metadata), s.record
    raise SystemExit(f"{key} was not evaluated on {task}")


def main():
    if sys.argv[1:2] == ["prepare"]:
        return prepare(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["cadence", "location", "location_levels", "reuse", "images", "pusht", "pusht_plans", "pusht_state",
                                    "tworoom", "kitchen", *WHOLE])
    p.add_argument("key")
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--any-archive", action="store_true", help="pusht_state only: accept an archive other than the complete branches.zip")
    p.add_argument("--donors", type=Path, default=Path(__file__).with_name("donors.json"), help="reference only")
    p.add_argument("--records", type=Path, help="reference only: records.csv of the dataset, to name inputs by record ID")
    a = p.parse_args()
    if a.task in WHOLE and a.limit is not None:
        p.error("--limit does not apply to this task")
    if a.task == "reference" and a.key != "dinof":
        p.error("reference was evaluated for dinof only")
    import torch
    torch.manual_seed(20261226)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.task in WHOLE:
        from . import reference, risk
        info, examples = (reference.run(a.archive, a.donors, a.records) if a.task == "reference" else
                          risk.run(a.archive, a.key))
        a.out.write_text(json.dumps(dict(task=a.task, model=info, examples=examples), allow_nan=False) + "\n")
        return
    info, record = build(a.task, a.key, a.archive, a.any_archive)
    examples = {}
    with zipfile.ZipFile(a.archive) as z, torch.inference_mode():
        for name in sorted(n for n in z.namelist() if n.endswith(".npz"))[:a.limit]:
            raw = z.read(name)
            with np.load(io.BytesIO(raw), allow_pickle=False) as item:
                uid = Path(name).stem
                scores = record(item, uid) if a.task == "pusht_state" else record(item)
                examples[uid] = dict(input_sha256=hashlib.sha256(raw).hexdigest(), **scores)
    a.out.write_text(json.dumps(dict(task=a.task, model=info, examples=examples), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
