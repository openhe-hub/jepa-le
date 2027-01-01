"""From change maps to location decisions. CPU only, needs numpy.

    python3 -m jle_models.location_scores ARCHIVE.zip MAPS.json OUT.csv

ARCHIVE.zip is the input archive and MAPS.json the output of the task `location` on it. Each record has two
windows. Entry s_ij of a row is the correlation of the map of window i with the map of real RGB change of
window j, centered and weighted by the visible pixels of each cell. The rows are those of the released table
`location`. `both_right` is 1 if each window picks its own future by more than 1e-6.

The real change is the mean absolute RGB difference of adjacent frames within 8-11. The rows `rgb, control` use
the same measure within the observed frames 4-7 as the map. Optical flow is not included.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

TOLERANCE = 1e-6
FUTURE, OBSERVED = 8, 4
COLUMNS = ["example", "input_sha256", "model", "source_map", "s00", "s01", "s10", "s11", "both_right"]


def rgb_change(rgb, visible, start=FUTURE):
    """[windows, 16] mean absolute change over frames start to start + 3, and the [16] visible pixels per cell."""
    valid = visible.repeat(16, axis=0).repeat(16, axis=1)
    count = valid.reshape(4, 64, 4, 64).sum((1, 3))
    maps = []
    for frames in rgb:
        step = np.abs(np.diff(frames[start:start + 4].astype(np.float32), axis=0)).mean((0, 3), dtype=np.float64)
        total = (step * valid).reshape(4, 64, 4, 64).sum((1, 3), dtype=np.float64)
        maps.append((total / np.maximum(count, 1)).ravel())
    return np.stack(maps), count.ravel().astype(float)


def correlate(maps, change, pixels):
    """[2, 16] maps, [2, 16] real change and [16] visible pixels. Returns s[map window, change window]."""
    def unit(x):
        w = pixels / pixels.sum()
        d = (x - (x * w).sum(-1, keepdims=True)) * np.sqrt(w)
        length = np.linalg.norm(d, axis=-1, keepdims=True)
        return np.divide(d, length, out=np.zeros_like(d), where=length > 1e-10), length[..., 0] > 1e-10
    maps, change = np.asarray(maps, float), np.asarray(change, float)
    if maps.shape != (2, 16) or change.shape != (2, 16) or not np.isfinite(maps).all() or pixels.sum() <= 0:
        raise ValueError("Expected two 4 x 4 maps")
    a, _ = unit(maps)
    b, varies = unit(change)
    return a @ b.T if varies.all() else np.zeros((2, 2))


def both_right(s):
    return bool(s[0, 0] - s[0, 1] > TOLERANCE and s[1, 0] - s[1, 1] < -TOLERANCE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run = json.loads(a.maps.read_text())
    if run["task"] != "location":
        raise SystemExit("Expected the output of the task location")
    key, rows = run["model"]["key"], []
    with zipfile.ZipFile(a.archive) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.endswith(".npz")}
        for example, e in run["examples"].items():
            raw = z.read(names[example])
            if hashlib.sha256(raw).hexdigest() != e["input_sha256"]:
                raise SystemExit(f"{example}: the maps belong to another input")
            with np.load(io.BytesIO(raw), allow_pickle=False) as item:
                rgb, visible = item["rgb"], item["visible"]
            change, pixels = rgb_change(rgb, visible)
            maps = {(key, k): np.asarray(v, float)[:, 1:] for k, v in e["activity"].items()}
            if "alternative" in e:
                maps[key, "prediction_other_distance"] = np.asarray(e["alternative"]["prediction"], float)[:, 1:]
            maps["rgb", "control"] = rgb_change(rgb, visible, OBSERVED)[0]
            for (model, name), m in maps.items():
                s = correlate(m, change, pixels)
                rows.append([example, e["input_sha256"], model, name, *s.ravel().tolist(), int(both_right(s))])
    with a.out.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([COLUMNS, *rows])
    for model, name in dict.fromkeys((r[2], r[3]) for r in rows):
        hit = [r[-1] for r in rows if (r[2], r[3]) == (model, name)]
        print(f"{model:10} {name:26} both right {sum(hit)} of {len(hit)}")


if __name__ == "__main__":
    main()
