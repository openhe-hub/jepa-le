"""Standard-library scorer for paired choices, rollout contrasts and event probabilities.

Private rows and prediction rows are separate JSONL files, joined by opaque ID.
The scorer requires one row per ID, permits shuffled delivery, and rejects missing outputs.
"""
import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import fmean

BASE={'id','axis','panel','field','unit','group'}
PAIR={'A','B','C','E'}
SPEC={**{k:{'correct','epsilon'} for k in PAIR},'D':{'epsilon'},'F':{'outcome'}}


def strict(items):
    d=dict(items)
    if len(d)!=len(items):
        raise ValueError('Duplicate object key')
    return d


def lines(path):
    with Path(path).open(encoding='utf-8') as f:
        for text in f:
            yield json.loads(text,object_pairs_hook=strict)


def number(x):
    if type(x) not in (int,float) or not isfinite(x):
        raise ValueError('Expected a finite real number')
    return float(x)


def identity(x):
    if type(x) is not str or not x or x.strip()!=x or not x.isprintable():
        raise ValueError('Invalid identifier')
    return x


def pairs(x,y,epsilon):
    if not isinstance(x,list) or len(x)!=2 or any(type(r) is not list or len(r)!=2 for r in x):
        raise ValueError('Expected a two-by-two matrix. Higher scores win.')
    if type(y) is not list or any(type(i) is not int for i in y) or sorted(y)!=[0,1]:
        raise ValueError('Keys must require choosing different candidates')
    a,b=[number(number(r[k])-number(r[1-k])) for r,k in zip(x,y)]
    c=number(a+b)
    # Signed margins are oriented toward the correct answer on each row.
    equal=abs(a)<=epsilon or abs(b)<=epsilon
    both=a>epsilon and b>epsilon
    reversed_=a < -epsilon and b < -epsilon
    fixed=not (both or reversed_ or equal)
    return dict(paired=int(both),reversed=int(reversed_),fixed=int(fixed),tie=int(equal),
                single=((a>epsilon)+(b>epsilon))/2,shift=int(c>epsilon))


def evaluate(ref,score):
    axis=ref['axis']
    if axis=='F':
        target=ref['outcome']
        p=number(score)
        if type(target) is not int or target not in (0,1) or not 0<=p<=1:
            raise ValueError('Need a binary outcome and a probability in [0,1]')
        return dict(brier=(p-target)**2,event=target)
    e=number(ref['epsilon'])
    if e<0:
        raise ValueError('Negative tolerance')
    if axis=='D':
        if type(score) is not list or len(score)!=2:
            raise ValueError('Expected [direct, feedback]')
        direct,feedback=map(number,score)
        if max(abs(direct),abs(feedback))>1+1e-6:
            raise ValueError('Cosine out of range')
        gain=feedback-direct
        return dict(change=gain,worse=int(gain < -e),tie=int(abs(gain)<=e))
    return pairs(score,ref['correct'],e)


def mean(items):
    return {k:fmean(x[k] for x in items) for k in items[0]}


def score(private,predictions):
    labels={}
    units={}
    for r in private:
        if type(r) is not dict or r.get('axis') not in SPEC or set(r)!=BASE|SPEC[r['axis']]:
            raise ValueError('Invalid private fields')
        for name in BASE:
            identity(r[name])
        if r['id'] in labels:
            raise ValueError('Duplicate key ID')
        labels[r['id']]=r
        ix=(r['axis'],r['panel'],r['field'],r['unit'])
        if units.setdefault(ix,r['group'])!=r['group']:
            raise ValueError('One unit spans several source groups')
    if not labels:
        raise ValueError('Empty key')
    panel=defaultdict(lambda:defaultdict(list))
    used=set()
    for p in predictions:
        if type(p) is not dict or set(p)!={'id','scores'}:
            raise ValueError('Only ID and scores are allowed')
        uid=identity(p['id'])
        if uid not in labels or uid in used:
            raise ValueError('Extra or repeated prediction')
        used.add(uid)
        key=labels[uid]
        ix=key['axis'],key['panel'],key['field']
        denom=key['group'] if key['axis']=='F' else key['unit']
        panel[ix][denom].append(evaluate(key,p['scores']))
    if len(used)!=len(labels):
        raise ValueError('Missing predictions')
    groups=defaultdict(set)
    for ix,v in units.items():
        groups[ix[:3]].add(v)
    rows=[]
    for (axis,name,field),block in sorted(panel.items()):
        estimates=mean([mean(block[k]) for k in sorted(block)])
        rows.append(dict(axis=axis,panel=name,field=field,trials=sum(map(len,block.values())),
                         groups=len(groups[axis,name,field]),averaged_over='groups' if axis=='F' else 'units',
                         denominator=len(block),metrics=estimates))
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('private',type=Path)
    ap.add_argument('predictions',type=Path)
    args=ap.parse_args()
    print(json.dumps(score(lines(args.private),lines(args.predictions)),allow_nan=False,indent=2))
