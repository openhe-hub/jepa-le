"""Run a two-choice predictor on the JLE Rails RGB evaluation set."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from score import score


def centers(frame):
    """Locate the two saturated disks in a rendered Rails frame."""
    y, x = np.nonzero(np.ptp(frame, axis=2) > 80)
    points = np.column_stack((y, x))
    # The orientation varies, but only one axis separates the lanes.
    lane_axis = np.argmax(np.ptp(points, axis=0))
    first = points[:, lane_axis] < 128
    if first.all() or not first.any():
        raise ValueError('Expected two disks')
    return np.stack([points[first].mean(axis=0), points[~first].mean(axis=0)])


def predict(history):
    """Extrapolate both disks without accounting for collisions."""
    last = centers(history[-1])
    predicted = last + (last - centers(history[-2]))

    def compare(candidate):
        return -float(np.square(centers(candidate[0]) - predicted).sum())

    return compare


def evaluate(path, callback=predict):
    labels, predictions = [], []
    with ZipFile(path) as bundle:
        rows = json.loads(bundle.read('index.json'))
        for row in rows:
            raw = bundle.read(row['id'] + '.npz')
            if hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise ValueError('Changed RGB input')
            with np.load(BytesIO(raw), allow_pickle=False) as arrays:
                rgb = arrays['rgb']
            if rgb.shape != (2, 24, 256, 256, 3) or rgb.dtype != np.uint8:
                raise ValueError('Unexpected input format')
            for i, trial in enumerate(row['trials']):
                frames = rgb[i]
                if not np.array_equal(frames[7], frames[15]):
                    raise ValueError('Different final frames')
                # Each predictor sees just one history before either candidate.
                scores = []
                for start in (0, 8):
                    compare = callback(frames[start:start+8].copy())
                    scores.append([float(compare(frames[j:j+4].copy())) for j in (16, 20)])
                uid = f"{row['id']}-{i}"
                panel = '/'.join((row['layout'], row['kind'], trial['pace']))
                labels.append(dict(id=uid, axis='B', field='physics', panel=panel,
                                   group=row['group'], unit=row['group'],
                                   correct=trial['answers'], epsilon=1e-6))
                predictions.append(dict(id=uid, scores=scores))
    return score(labels, predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=Path(__file__).with_name('sample.zip'))
    print(json.dumps(evaluate(parser.parse_args().archive), indent=2))
