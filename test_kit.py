import copy
import json
import random
import unittest
from math import inf
import numpy as np

from example import demo
from history import trials
from score import score,strict


class Portable(unittest.TestCase):
    def setUp(self):
        self.labels,self.results=map(list,zip(*demo()))

    def test_all(self):
        rows=score(self.labels,reversed(self.results))
        self.assertEqual(rows,score(self.labels,self.results))
        m=[r['metrics'] for r in rows]
        self.assertEqual((m[0]['paired'],m[1]['fixed'],m[2]['reversed'],m[4]['tie']),(1,1,1,1))
        self.assertAlmostEqual(m[3]['change'],-.1)
        self.assertEqual(m[5]['brier'],.0625)

    def test_fail_closed(self):
        bad=self.results
        for rows in [bad[1:],bad+bad, bad[:-1]+[dict(id='x',scores=1.)]]:
            self.assertRaises(ValueError,score,self.labels,rows)
        self.assertRaises(ValueError,score,self.labels+self.labels[:1],self.results)
        self.assertRaises(ValueError,json.loads,'{"id":0,"id":1}',object_pairs_hook=strict)
        for ix,v in [(0,[[inf,0],[0.,1.]]),(1,[[True,0],[0.,1.]]),(3,[1.7,0.]),(4,[]),(5,-.1),(5,1.1)]:
            raw=copy.deepcopy(self.results)
            raw[ix]['scores']=v
            self.assertRaises(ValueError,score,self.labels,raw)

    def test_known_means(self):
        f=self.labels[-1]
        gold=[dict(f,id=str(i),unit=str(i),group='x' if i<2 else 'y') for i in range(3)]
        pred=[dict(id=str(i),scores=float(i==2)) for i in range(3)]
        self.assertEqual(score(gold,pred)[0]['metrics']['brier'],.5)
        b=self.labels[0]
        alt=[dict(b,id=str(i),unit=str(i),group='x' if i<2 else 'y') for i in range(3)]
        scores=[dict(id=str(i),scores=self.results[int(i==2)]['scores']) for i in range(3)]
        self.assertAlmostEqual(score(alt,scores)[0]['metrics']['paired'],2/3)

    def test_history_callback_boundaries(self):
        rgb=np.zeros((2,24,256,256,3),np.uint8)
        rgb[:,0]=30
        rgb[:,8]=40
        rgb[:,16:20]=31
        rgb[:,20:]=41
        events=[]
        def predict(x,mask):
            self.assertEqual(x.shape,(8,256,256,3))
            self.assertFalse(np.shares_memory(x,rgb))
            self.assertEqual(mask.shape,(16,16))
            events.append('history')
            def compare(option):
                self.assertEqual(option.shape,(4,256,256,3))
                self.assertFalse(np.shares_memory(option,rgb))
                events.append('option')
                return -abs(float(x[0,0,0,0])+1-option[0,0,0,0])
            return compare
        for _,rows,opts,v in trials(rgb,np.ones((16,16),bool),random.Random(37),predict):
            self.assertEqual(np.argmax(v,axis=1).tolist(),[opts.index(r) for r in rows])
        self.assertEqual(events,(['history']*2+['option']*4)*2)
