"""Recompute all 90 batch counts and 70 domain or macro estimates from released scores."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

from score import pairs


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def replay(folder):
    fields = defaultdict(list)
    batches = defaultdict(list)
    seen = set()
    for r in rows(folder / 'trials.csv'):
        uid = r['key'], r['record'], r['window']
        if uid in seen:
            raise ValueError('Repeated trial')
        seen.add(uid)
        value = pairs([[float(r[k]) for k in ('ss','sf')],
                       [float(r[k]) for k in ('fs','ff')]], [0,1], 1e-6)
        batches[r['panel'],r['key']].append(value)
        fields[r['domain'],r['key']].append(value)
    if len(seen) != 26000 or len(fields) != 60 or len(batches) != 90:
        raise ValueError('Incomplete trial table')
    counts = list(rows(folder / 'batches.csv'))
    estimates = list(rows(folder / 'cadence.csv'))
    if len(counts) != 90 or len(estimates) != 70:
        raise ValueError('Incomplete reference tables')
    for row in counts:
        block = batches[row['panel'],row['key']]
        if (len(block), sum(x['paired'] for x in block), sum(x['shift'] for x in block),
            sum(2*x['single'] for x in block)) != tuple(int(row[k]) for k in
                                                       ('pairs','paired','shift','single_correct')):
            raise ValueError('Batch mismatch: '+str(row))
    for row in estimates:
        for metric in ['paired','shift','single']:
            means = [fmean(v[metric] for v in block) for (domain,key),block in fields.items()
                     if key == row['key'] and row['domain'] in ('macro',domain)]
            if not isclose(fmean(means), float(row[metric]), abs_tol=1e-10, rel_tol=0):
                raise ValueError('Estimate mismatch: '+str(row))
    print('Verified 26,000 trials, 90 batch counts and 70 sets of point estimates.')


if __name__ == '__main__':
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))
