"""LeWM TwoRoom action screening with paired, goal-independent open-loop forecasts."""
import json
from pathlib import Path

KEY='lewm_rooms'
SPEC=dict(repo='quentinll/lewm-tworooms',revision='77adaae0bc31deab21c93740d1f8bb947cd0bdec',
          license='mit',file='weights.pt',bytes=72290849,
          sha256='566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd')
# Official TwoRoom training actions. Terminal NaNs excluded, per eval.py.
STATS=dict(action_mean=[0.0030934159554243212,-0.05298253984909538],
           action_std=[0.867547357428919,0.8686383074906906],
           count=910809,ddof=0,training_hash='494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca')
from .base import WEIGHTS


def prepare():
    from . import prepare as prep
    prep.REGISTRY[KEY]=SPEC
    prep.prepare(KEY,WEIGHTS)


def scorer():
    import torch
    from .base import DEVICE
    from .branches import LeWM,make_lewm
    from .prepare import require
    from .source import SOURCES
    folder=WEIGHTS/KEY
    info=json.loads((folder/'files.json').read_text())
    if any(info[k]!=v for k,v in SPEC.items()):
        raise ValueError('Wrong checkpoint')
    for name,digest in info['files'].items():
        if Path(name).name!=name:
            raise ValueError(name)
        require(folder/name,digest)
    require(folder/SPEC['file'],SPEC['sha256'],SPEC['bytes'])
    cfg=json.loads((folder/'config.json').read_text())
    if (cfg['predictor']['num_frames'],cfg['action_encoder']['input_dim'],
        cfg['encoder']['image_size'], cfg['encoder']['patch_size'])!=(3,10,224,14):
        raise ValueError('Unexpected official model geometry')
    class RoomModel(LeWM):
        def __init__(self):
            self.stats=STATS
            self.net=make_lewm(WEIGHTS)
            state=torch.load(folder/SPEC['file'],map_location='cpu',weights_only=True)
            self.net.load_state_dict(state,strict=True)
            self.net.eval().requires_grad_(False).to(DEVICE)
            self.info=dict(key=KEY,**info,parameters=sum(x.numel() for x in self.net.parameters()),
                           source_revision=SOURCES['stable-worldmodel']['revision'],stats=STATS)
    return RoomModel()


def measure(engine,data,control):
    import numpy as np
    import torch
    from .base import DEVICE
    from .branches import distances
    feedback=(5,10,15,20) if 't10' in data.files else (15,)
    fields=['actions','endpoint','goal','initial']+(['middle'] if len(feedback)==1 else [f't{t}' for t in feedback])
    if sorted(data.files)!=sorted(fields):
        raise ValueError('Unexpected labels')
    start=data['initial']
    a=data['actions']
    if start.dtype!=np.uint8 or start.shape!=(2,224,224,3) or a.shape!=(2,25,2) or not np.max(np.abs(a))<=1:
        raise ValueError('Bad branch data')
    a=torch.from_numpy(np.tile(a,(2,1,1))).float().to(DEVICE)
    z=engine.encode(start,None)['visual'].repeat_interleave(2,dim=0)
    pred=engine.predict({'visual':z},a)['visual']
    # Perturb only late controls and require the preceding rollout to stay unchanged.
    if control:
        probe=a.clone()
        probe[:,15:]=-probe[:,15:]
        p=engine.predict({'visual':z},probe)['visual']
        torch.testing.assert_close(pred[:,:3],p[:,:3],rtol=1e-5,atol=1e-6)
        if torch.allclose(pred[:,-1],p[:,-1]):
            raise ValueError('No response to perturbed actions')
    def bank(name):
        x=data[name]
        if x.shape!=(2,2,224,224,3) or x.dtype!=np.uint8:
            raise ValueError(name)
        return engine.encode(x.reshape(4,224,224,3),None)['visual']
    models=dict(pred=pred[:,-1],copy=z,other_layout=pred[[2,3,0,1],-1])
    if hasattr(engine,'predict_schedule'):
        for label,schedule in [('chunks_10_10_5',[10,10,5]),('chunks_5_10_10',[5,10,10]),('chunks_1x25',[1]*25)]:
            rolled=engine.predict_schedule({'visual':z},a,schedule)
            if rolled.shape[:2]!=(4,len(schedule)) or sum(schedule)!=25:
                raise ValueError('Unexpected temporal aggregation')
            models[label]=rolled[:,-1]
        if control:
            ref=engine.predict_schedule({'visual':z},a,[5]*5)
            torch.testing.assert_close(ref,pred,rtol=1e-5,atol=1e-6)
    for t in feedback:
        mid=bank('middle' if len(feedback)==1 else f't{t}')
        restart=engine.predict({'visual':mid},a[:,t:])['visual'][:,-1]
        suffix=str(t) if len(feedback)>1 else ''
        models['mid'+suffix]=mid
        models['restart'+suffix]=restart
    truth,goal=bank('endpoint'),bank('goal')
    models['truth']=truth
    # Each query scores only actions in its own layout; preserve full tables for audits.
    return dict(goal_cost={k:distances(v,goal).cpu().tolist() for k,v in models.items()},
                terminal_cost=distances(pred[:,-1],truth).cpu().tolist(),
                state_shift=distances(pred[:,-1],pred[:,-1]).cpu().tolist())
