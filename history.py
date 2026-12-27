"""Reference history-only callback and randomized candidate scoring on frozen rate packs.

The driver owns the private side of the evaluation. A learner receives a copy
of one 8-frame history and its mask. Its returned function scores one 4-frame
option at a time. The two histories need not arrive in a particular order.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
if __package__:
    from .score import score
else:
    from score import score

PACKS=('speed','speed-pusht','speed-phys101','speed-wp',*('speed-extra'+str(i) for i in range(1,6)))


def predict(history,mask):
    """Example using last-step absolute RGB change. No weights or auxiliary labels."""
    valid=mask.repeat(16,axis=0).repeat(16,axis=1)
    h=np.ascontiguousarray(history[-2:,valid],dtype=np.float32)
    last=float(abs(h[1]-h[0]).mean())

    def value(option):
        y=np.ascontiguousarray(option[:,valid],dtype=np.float32)
        trial=np.concatenate([h[1:],y])
        return -abs(last-float(np.abs(np.diff(trial,axis=0)).mean()))

    return value


def trials(rgb,valid,generator,callback):
    if (rgb.shape!=(2,24,256,256,3) or rgb.dtype!=np.uint8 or valid.shape!=(16,16)
        or valid.dtype!=bool or not valid.any() or not np.array_equal(rgb[:,7],rgb[:,15])):
        raise ValueError('Unexpected candidate bank')
    for p in generator.sample([0,1],2):
        picture=rgb[p]
        options=generator.sample([0,1],2)
        rows=generator.sample([0,1],2)
        forecasts=[callback(picture[8*i:8*i+8].copy(),valid.copy()) for i in rows]
        values=[[float(fn(picture[16+4*j:20+4*j].copy())) for j in options] for fn in forecasts]
        yield p,rows,options,values


def evaluate(folder,callback=predict,seed=28421,verify=False):
    if folder.name not in PACKS:
        raise ValueError('Only the registered B rate pairs have these option semantics')
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    root=folder/'pack'
    labels=folder/'targets.json'
    meta=json.loads((folder/'summary.json').read_text())
    if meta['targets_sha256']!=sha(labels) or meta['pack_sha256']!=sha(root/'INPUT.sha256'):
        raise ValueError('Unrecognized input or label manifest')
    keys=json.loads(labels.read_text())
    for r in keys:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+',r['id']):
            raise ValueError('Invalid ID')
    if (len(keys)!=len({r['input_sha'] for r in keys}) or len(keys)!=len({r['id'] for r in keys})
        or len(keys)!=meta['records'] or (root/'INPUT.sha256').read_text()!=''.join(
            r['input_sha']+'  inputs/'+r['id']+'.npz\n' for r in sorted(keys,key=lambda k:k['id']))):
        raise ValueError('Input and answer sets differ')
    rng=random.Random(seed)
    gold=[];pred=[];errors=[]
    for r in rng.sample(keys,len(keys)):
        src=root/'inputs'/(r['id']+'.npz')
        if src.is_symlink() or sha(src)!=r['input_sha']:
            raise ValueError('Input identity mismatch')
        with np.load(src,allow_pickle=False) as data:
            if sorted(data.files)!=['rgb','visible']:
                raise ValueError('An input archive contains unexpected fields')
            rgb,valid=data['rgb'],data['visible']
        for idx,rows,cols,scores in trials(rgb,valid,rng,callback):
            if verify:
                if callback is not predict:
                    raise ValueError('Numerical identity check is for the reference method only')
                refs=r['anchors'][idx]['rate_reference']
                for values,i in zip(scores,rows):
                    ref=refs[('slow','fast')[i]]
                    for value,j in zip(values,cols):
                        errors.append(abs(value+abs(ref['last_step']-ref['candidates'][('slow','fast')[j]])))
            key=f"{rng.getrandbits(112):028x}"
            gold.append(dict(id=key,axis='B',panel=folder.name,field=r['field'],
                      unit=r['id'],group=r['group'],correct=[cols.index(j) for j in rows],epsilon=1e-6))
            pred.append(dict(id=key,scores=scores))
    rng.shuffle(pred)
    if verify and (len(errors)!=len(keys)*8 or max(errors)>1e-6):
        raise ValueError(f"Unexpected difference from stored reference. Range {min(errors)} to {max(errors)}")
    return dict(results=score(gold,pred),inputs=meta['pack_sha256'],records=len(keys),
                trial_pairs=len(gold),scalar_checks=len(errors),max_error=max(errors) if errors else None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folders',type=Path,nargs='+')
    ap.add_argument('--seed',type=int,default=28421)
    a=ap.parse_args()
    if len({f.name for f in a.folders})!=len(a.folders):
        raise ValueError('Duplicate panel')
    result={}
    for f in a.folders:
        result[f.name]=evaluate(f,seed=a.seed,verify=True)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
