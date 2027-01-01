"""Normalized regret of the choice among 48 plans in PushT. NumPy only, no GPU.

    python3 -m jle_models.regret OUT.json plans.zip pusht_pool_plans.csv.gz

OUT.json is the output of the task `pusht_plans`, and the table of simulator results is in the score
package. For each goal a model picks the cheapest of the 48 plans that park at another place. Regret is
the object error of that plan minus the smallest one. It is summed over all goals and divided by the
same sum for a uniform random choice: 0 is best and 1 is random. Equal costs count as the mean of the
tied plans, with a tolerance of 0.0000001 times the largest cost of a real endpoint of that start.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import zipfile

import numpy as np


def regret(cost, real, error, parking):
    """Arrays over starts: cost, real and error (n, 64, 4), parking (n, 64). Goal g parks at place g.

    cost is scored. real holds the costs of the encoded real endpoints, which set the tolerance.
    """
    cost, real, error = (np.asarray(x, float) for x in (cost, real, error))
    allowed = np.asarray(parking)[:, :, None] != np.arange(4)
    if not (cost.shape == real.shape == error.shape == allowed.shape) or not (allowed.sum(1) == 48).all():
        raise ValueError("Expected 64 plans and 4 goals per start, with 48 candidates per goal")
    if np.isnan(cost).any() or not np.isfinite(error).all():
        raise ValueError("Missing costs or errors")
    tol = 1e-7 * np.maximum(real.max((1, 2)), 1e-12)
    c = np.where(allowed, cost, np.inf)
    pick = allowed & (c <= c.min(1, keepdims=True) + tol[:, None, None])
    best = np.where(allowed, error, np.inf).min(1)
    chosen = (error * pick).sum(1) / pick.sum(1)
    random = (error * allowed).sum(1) / 48
    return float((chosen - best).sum() / (random - best).sum())


def simulator(path):
    """Object errors (64, 4) and parking places (64,) of each start."""
    rows = {}
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            plans = rows.setdefault(r["example"], [])
            if int(r["plan"]) != len(plans):
                raise ValueError("Unexpected order of the plans")
            plans.append([int(r["parking"]), *(float(r[f"object_error_g{g}"]) for g in range(4))])
    return {u: (np.array(v)[:, 1:], np.array(v)[:, 0].astype(int)) for u, v in rows.items()}


def score(out, archive, table):
    """Regret of the forecasts and of the encoded real endpoints over the starts in an output."""
    d = json.loads(Path(out).read_text())
    if d["task"] != "pusht_plans":
        raise ValueError("Expected the output of pusht_plans")
    with zipfile.ZipFile(archive) as z:
        index = {r["id"]: r for r in json.loads(z.read("index.json"))}
    truth, x = simulator(table), []
    for uid, e in d["examples"].items():
        r, (error, parking) = index[uid], truth[uid]
        if r["sha256"] != e["input_sha256"] or r["parking"] != parking.tolist():
            raise ValueError(f"The archive, the output and the table disagree on {uid}")
        g = np.argsort(r["goal_parking"])       # goals of the table are in the order of their parking place
        x.append((np.asarray(e["pred_goal"], float)[:, g], np.asarray(e["true_goal"], float)[:, g], error, parking))
    pred, real, error, parking = (np.stack(v) for v in zip(*x))
    return dict(starts=len(x), goals=4 * len(x), forecast=regret(pred, real, error, parking), real=regret(real, real, error, parking))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("table", type=Path)
    a = p.parse_args()
    print(json.dumps(score(a.out, a.archive, a.table)))
