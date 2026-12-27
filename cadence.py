"""Evaluate one released short/long-interval archive without extracting it."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np

from history import PACKS, predict, trials
from score import score


def evaluate(archive, callback=predict, seed=28421):
    archive = Path(archive)
    if archive.stem not in PACKS:
        raise ValueError('Choose a cadence archive such as speed.zip')
    rng = random.Random(seed)
    labels, predictions = [], []
    with ZipFile(archive) as z:
        index = json.loads(z.read('index.json'))
        for row in rng.sample(index, len(index)):
            blob = z.read(row['id'] + '.npz')
            if hashlib.sha256(blob).hexdigest() != row['sha256']:
                raise ValueError('RGB checksum mismatch')
            with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
                rgb, mask = arrays['rgb'], arrays['visible']
            for window, order, columns, values in trials(rgb, mask, rng, callback):
                ref = row['trials'][window]['answers']
                uid = row['id'] + '-' + str(window)
                labels.append(dict(id=uid, axis='B', panel=archive.stem, field=row['field'],
                                   unit=row['id'], group=row['group'], epsilon=1e-6,
                                   correct=[columns.index(ref[i]) for i in order]))
                predictions.append(dict(id=uid, scores=values))
    return score(labels, predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(json.dumps(evaluate(parser.parse_args().archive), indent=2))
