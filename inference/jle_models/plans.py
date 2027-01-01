"""Two further PushT tests: the choice among many executed plans, and the supplied pusher state.

`pusht_plans` scores 64 executed plans against 4 goals from one start, for the forecast and for the
encoded real endpoints. `pusht_state` repeats the paired test of DINO-WM and JEPA-WM with the initial
pusher state kept, replaced by the training mean, or taken from another start.
Only visual distances are returned.
"""
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import torch

from .base import DEVICE
from .branches import META_STATS, distances, evaluate

CHUNK = 16
# `input_manifest_sha256` of `branches` in panels.csv of the dataset. It fixes the files and their order.
BRANCHES = "27fc5534965c6cce66f459f7d1b2caebc069742f2ceec2b6457e958db6ee237b"


@torch.inference_mode()
def endpoints(net, start, proprio, actions, images):
    """Forecasts after 25 commands from one start, and encodings of images."""
    z0 = net.encode(start[None], proprio[None])
    act = torch.from_numpy(np.ascontiguousarray(actions)).to(DEVICE).float()
    pred = []
    for part in act.split(CHUNK):
        z = {k: v.expand(len(part), *v.shape[1:]) for k, v in z0.items()}
        pred.append(net.predict(z, part)["visual"][:, -1])
    # The state does not enter the visual features of any of the ten encoders.
    enc = [net.encode(images[i:i+CHUNK], np.repeat(proprio[None], len(images[i:i+CHUNK]), 0))["visual"]
           for i in range(0, len(images), CHUNK)]
    return z0["visual"], torch.cat(pred), torch.cat(enc)


class Plans:
    def __init__(self, base):
        self.net, self.info = base.net, base.info
        self.metadata = dict(metric="MSE, visual features", step=25, candidates=64, goals=4)

    def record(self, item):
        """Rows are plans and columns are goals, both in the order of the input file."""
        ends, goals, act = item["ends"], item["goals"], item["actions"]
        if ends.shape != (64, 224, 224, 3) or goals.shape != (4, 224, 224, 3) or act.shape != (64, 25, 2):
            raise ValueError("Unexpected geometry of the plans")
        start, pred, enc = endpoints(self.net, item["start"], item["proprio"], act, np.concatenate([ends, goals]))
        true, goal = enc[:64], enc[64:]
        p, t = pred.flatten(1).double(), true.flatten(1).double()
        out = dict(pred_goal=distances(pred, goal), true_goal=distances(true, goal), start_goal=distances(start, goal)[0],
                   pred_own=(p - t).square().mean(1), true_start=distances(true, start)[:, 0], pred_start=distances(pred, start)[:, 0],
                   true_center=(t - t.mean(0)).square().mean(1), pred_center=(p - p.mean(0)).square().mean(1))
        # A diverged rollout is never the nearest candidate. Keep the count, JSON has no infinities.
        out = {k: torch.nan_to_num(v, nan=1e300, posinf=1e300) for k, v in out.items()}
        return dict(nonfinite=int((~torch.isfinite(p).all(1)).sum()), **{k: v.cpu().tolist() for k, v in out.items()})


class Starts:
    """The other start of each start: the next identifier in sorted order, cyclic over the whole archive.

    The evaluated order needs all 320 files of branches.zip, so their digests are checked first.
    With `any_archive` another archive is accepted. Its other starts differ from the evaluated ones.
    """

    def __init__(self, path, any_archive=False):
        self.zip = zipfile.ZipFile(path)
        self.names = sorted(n for n in self.zip.namelist() if n.endswith(".npz"))
        rows = [f"{hashlib.sha256(self.zip.read(n)).hexdigest()}  inputs/{Path(n).name}\n" for n in self.names]
        self.complete = hashlib.sha256("".join(rows).encode()).hexdigest() == BRANCHES
        if not self.complete and not any_archive:
            raise SystemExit("pusht_state needs the complete branches.zip, because the other start is the next one in the "
                             "whole archive. Use --limit to score fewer starts, or --any-archive to accept other starts.")
        if len(self.names) < 2:
            raise SystemExit("The archive holds no other start.")
        self.next = {Path(n).stem: self.names[(i + 1) % len(self.names)] for i, n in enumerate(self.names)}
        if len(self.next) != len(self.names):
            raise SystemExit("Repeated identifiers in the archive.")

    def state(self, uid):
        name = self.next[uid]
        with np.load(io.BytesIO(self.zip.read(name)), allow_pickle=False) as item:
            return Path(name).stem, item["proprio"]


class State:
    """The paired test with only the supplied state changed. State-dependent distances are dropped."""

    def __init__(self, base, starts):
        if not base.info["proprio"]:
            raise ValueError("The model has no state input")
        self.net, self.info, self.starts = base.net, base.info, starts
        self.metadata = dict(metric="MSE, visual features", steps=list(range(5, 26, 5)), state_mean=META_STATS["proprio_mean"],
                             other_start="next identifier, cyclic", starts=len(starts.names), evaluated_order=starts.complete)

    def record(self, item, uid):
        rgb, actions, own = item["rgb"], item["actions"], item["proprio"]
        mean = np.tile(np.asarray(META_STATS["proprio_mean"], np.float32), (*own.shape[:2], 1))
        other, state = self.starts.state(uid)
        out = {}
        for name, s in (("true", own), ("mean", mean), ("other_start", state)):
            r = evaluate(self.net, rgb, actions, s)
            out[name] = dict(steps={h: dict(visual=v["visual"]) for h, v in r["steps"].items()},
                             shuffle_index=r["shuffle_index"], supplied=np.asarray(s)[0, 0].astype(float).tolist())
        out["other_start"]["start"] = other
        return dict(pusher_state=out)
