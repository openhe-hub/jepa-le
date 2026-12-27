"""One artificial example of each metric. No original image, task or prediction is distributed."""
import argparse
import json
from pathlib import Path


def demo():
    for i,axis in enumerate('ABCDEF'):
        q=dict(axis=axis,id=f'example_{i}',panel='illustration',field='toy',unit='t',group='g')
        if axis=='F':
            q.update(outcome=1)
            value=.75
        elif axis=='D':
            q.update(epsilon=1e-6)
            value=[.5,.4]
        else:
            q.update(correct=[1,0],epsilon=1e-6)
            value={'A':[[1,3],[4,2]],'B':[[1,2],[1,2]],'C':[[4,1],[1,3]],'E':[[2,2],[3,1]]}[axis]
        yield q,dict(id=q['id'],scores=value)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('destination',type=Path)
    folder=ap.parse_args().destination
    folder.mkdir(exist_ok=False)
    gold,out=zip(*demo())
    for name,values in [('private',gold),('predictions',reversed(out))]:
        (folder/(name+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in values))
