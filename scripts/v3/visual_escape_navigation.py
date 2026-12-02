"""Single-cluster, camera-only action selection and paired simulation experiments."""
import argparse
import copy
import json
from collections import deque
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import long_single_navigation as nav
from scripts.v3.eval_dqn_10000 import get_panels

OUT = nav.OUT / 'visual_escape'
WIDTH = 12
PARAMS = {
    'straight': (0., 0., 0., 0.),
    'centre': (0., .35, .45, .0),
    'escape': (.95, .35, .15, .0),
    'escape_strong': (2., .65, .12, .0),
    'escape_near': (1.4, .25, .3, .40),
}
ESCAPE_NAMES=tuple(PARAMS)
TRACK_PRIORS=dict(track=(0.,.3,1.2,0.),track_soft=(0.,.25,.65,0.),
                  track_escape=(1.8,.35,1.05,0.),track_firm=(1.1,.3,2.1,0.))
PARAMS.update(TRACK_PRIORS)
CORRIDOR_OUT=OUT.parent/'visual_corridor'
PIXEL = .04


def features_for(name):
    if name in TRACK_PRIORS:
        from scripts.v3.visual_corridor_navigation import CorridorFeatures
        return CorridorFeatures()
    return LocalFeatures()



class LocalFeatures:
    """Use tracked goal distance over time to detect stalls; state resets for each release."""
    def __init__(self):
        self.history = deque()
        self.goal = self.side = None
        self.stall = 0.

    def __call__(self, obs, moves, masks, pos, now):
        delta = obs[:3]
        distance = np.linalg.norm(delta)
        axis = delta / max(distance, 1e-8)
        goal = pos + delta
        if self.goal is None or np.linalg.norm(self.goal-goal) > .01:
            self.history.clear()
            self.side = None
            self.stall = 0.
            self.goal = goal
        self.history.append((now, distance))
        while len(self.history) > 1 and now - self.history[1][0] >= 2.:
            self.history.popleft()
        elapsed = now - self.history[0][0]
        progress = (self.history[0][1]-distance)/max(elapsed, .1)
        if elapsed >= 1.4 and obs[9:12].all():
            trigger = np.clip((.38-progress)/.32, 0., 1.)
            self.stall = max(.88*self.stall, trigger)
        direction = moves / np.maximum(np.linalg.norm(moves, axis=1, keepdims=True), 1e-6)
        endpoint = .45 * direction
        gaps = []
        for mask, axes in zip(masks, ((0,1),(0,2))):
            # Treat the image boundary as unknown. Clearance is truncated by the crop.
            field = distance_transform_edt(np.pad(mask, 1))[1:-1,1:-1] * PIXEL
            xy = np.rint(40+endpoint[:,axes]/PIXEL).astype(int)
            gaps.append(field[xy[:,1],xy[:,0]])
        wall = np.min(gaps, axis=0)
        lateral = moves - np.outer(moves@axis, axis)
        if self.side is None or self.stall < .05:
            self.side = lateral[3 + int(np.argmax(wall[3:11]))].copy()
        preferred = lateral @ self.side / max(.01,np.linalg.norm(self.side))
        particle = np.ones(len(moves))
        for det in obs[21:56].reshape(5,7):
            if det[0]:
                rel = endpoint - .5*(det[4:]+obs[3:6])
                frac = np.clip((rel@det[1:4])/np.maximum(np.sum(rel*rel,axis=1),1e-9),0,1)
                particle = np.minimum(particle,np.linalg.norm(det[1:4]-frac[:,None]*rel,axis=1))
        # Straight-ahead has a modest margin; lateral steering can beat it when progress stalls.
        alignment = np.minimum(distance, .7)-np.linalg.norm(moves-moves[0],axis=1)*.36
        near = np.clip((2.2-distance)/1.4,0,1)
        return np.column_stack((alignment, self.stall*preferred, np.maximum(.24-wall,0),
                                np.minimum(wall,1.0)-min(wall[0],1.0), near*preferred*self.stall,
                                np.maximum(.33-particle,0), np.full(12,self.stall),
                                np.full(12,near), direction@axis, wall.clip(0,1.6),
                                particle, (direction@obs[3:6]).clip(-2,2))).astype('float32').ravel()


class VisualQ(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.prior = PARAMS[prior]
        self.adv = nn.Sequential(nn.Linear(WIDTH*2,32),nn.SiLU(),nn.Linear(32,1))
        self.value = nn.Sequential(nn.Linear(WIDTH*2,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.adv[-1].weight)
        nn.init.zeros_(self.adv[-1].bias)

    def forward(self,h,mask):
        x=h[:,-1].reshape(-1,12,WIDTH)
        z=torch.cat((x, h[:,0].reshape(-1,12,WIDTH)),dim=-1)
        a,b,c,d=self.prior
        prior=x[:,:,0]+a*x[:,:,1]-b*x[:,:,2]+c*x[:,:,3]+d*x[:,:,4]-2.8*x[:,:,5]
        residual=.22*torch.tanh(self.adv(z).squeeze(-1))
        q=prior+residual
        return (self.value(z[:,0])+q-q.mean(1,keepdim=True)).masked_fill(~mask,-1e8)


def route_info(j):
    row,team,flow=nav.random_route(j,'test')
    i=int(team[-1])
    return dict(index=j,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],
                start=row['starts'][i],target=row['targets'][i],flow=flow)


def panels(pool):
    path=OUT/'panels.json'
    if path.exists():
        return json.loads(path.read_text())
    prior=sum((list(x) for x in get_panels()),[])+json.loads((nav.OUT/'flow_observations/new_routes.json').read_text())
    identity=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
    used={identity(r) for r in prior}
    seeds={int(r['scene_seed']) for r in prior}
    groups={}
    for group,start,count in [('dev',65000,128),('confirm',80000,512)]:
        records=[]
        while len(records)<count:
            for r in pool.map(route_info, range(start,start+160),chunksize=4):
                if identity(r) not in used and r['scene_seed'] not in seeds and len(records)<count:
                    records.append(r)
                    used.add(identity(r))
                    seeds.add(r['scene_seed'])
            start+=160
        groups[group]=records
    path.write_text(json.dumps(groups))
    return groups


@lru_cache(maxsize=5)
def cached(name,ckpt):
    net=VisualQ(name)
    if ckpt:
        net.load_state_dict(torch.load((CORRIDOR_OUT if name in TRACK_PRIORS else OUT)/ckpt,weights_only=True))
    return net.eval()


def run(job):
    name,ckpt,j,split,eps=job
    row,team,flow=nav.random_route(j,split)
    training=split=='train'
    net=None if name=='rule' else cached(name,ckpt)
    r,tr,_=nav.episode(row,flow,team,'dqn' if net else 'rule',12,net,nav.SEED+j,
            visual_features=features_for(name) if net else None,
            first_contact_ends=True,training=training,epsilon=eps)
    i=int(team[-1])
    rec=dict(index=j,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
             target=row['targets'][i],flow=flow,ending=r['ending'],safe=r['safe'],time_s=r['time_s'],
             arrival_s=r['arrival_s'][i],actions=r['action_counts'][i])
    return rec,tr


def evaluate(pool,panel,group,name,checkpoint='',*,root=OUT):
    path=root/f'{group}_{name}_{Path(checkpoint).stem}.jsonl'
    if not path.exists():
        jobs=[(name,checkpoint,r['index'],'test',0) for r in panel]
        rows=[r for r,_ in pool.imap(run,jobs,chunksize=2)]
        assert all(all(r[k]==v for k,v in p.items()) for r,p in zip(rows,panel))
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    rank=[sum(r['safe'] for r in rows),-sum(r['ending']=='collision' for r in rows),
          -np.mean([r['time_s'] for r in rows])]
    print(group,name,checkpoint,rank,flush=True)
    return rank


def train(pool,name,episodes,*,root=OUT):
    final=f'{name}_train{episodes}.pt'
    log=root/f'{name}_training.jsonl'
    if (root/final).is_file() and log.is_file() and len(log.read_text().splitlines())==episodes:
        return final
    log.write_text('')
    torch.manual_seed(553)
    rng=np.random.default_rng(553)
    net=VisualQ(name)
    target=copy.deepcopy(net)
    opt=torch.optim.Adam(net.parameters(),lr=.0007)
    replay=deque(maxlen=4800)
    for k in range(0,episodes,32):
        key=f'{name}_train{k}.pt'
        nav.atomic_save(root/key,net.state_dict())
        jobs=[(name,key,23000+j,'train',max(.035,.16*(1-j/episodes))) for j in range(k,min(k+32,episodes))]
        rows=[]
        for r,tr in pool.imap(run,jobs,chunksize=1):
            rows.append(r)
            replay.extend(tr)
        with log.open('a') as out:
            out.writelines(json.dumps(r)+'\n' for r in rows)
        nav.update(net,target,opt,replay,rng,80)
    key=f'{name}_train{episodes}.pt'
    nav.atomic_save(root/key,net.state_dict())
    return key


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=20)
    ap.add_argument('--episodes',type=int,default=512)
    args=ap.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with get_context('fork').Pool(args.workers) as pool:
        panel=panels(pool)
        rank={name:evaluate(pool,panel['dev'],'dev',name) for name in ['rule',*ESCAPE_NAMES]}
        name=max(ESCAPE_NAMES,key=rank.get)
        final=train(pool,name,args.episodes)
        keys=['',f'{name}_train{args.episodes//2}.pt',final]
        results={key:evaluate(pool,panel['dev'],'dev',name,key) for key in keys}
        trained=max(keys[1:],key=results.get)
        (OUT/'selection.json').write_text(json.dumps(dict(name=name,trained=trained,dev=results,
             primary='trained vs rule, safe arrival',secondary='untrained prior vs rule'),indent=2))
        for arm,key in [('rule',''),(name,trained),(name,'')]:
            evaluate(pool,panel['confirm'],'confirm',arm,key)


if __name__=='__main__':
    main()
