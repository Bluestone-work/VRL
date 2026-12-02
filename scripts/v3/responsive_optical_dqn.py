"""Matched comparison of shorter decision intervals and finer lateral references."""
from collections import deque
import copy
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import direct_optical_dqn as direct

exp=direct.exp
OUT=exp.nav.OUT/'responsive_optical_dqn'
SETTINGS={'short':(2,1.),'fine':(5,.50),'short_fine':(2,.50)}
INITIAL=json.loads((direct.OUT/'selection.json').read_text())['trained']


def job(args):
    j,split,setting,mode,path,eps=args
    row,team,flow=exp.nav.random_route(j,split)
    i=int(team[-1])
    ticks,scale=SETTINGS[setting] if setting in SETTINGS else (5,1.)
    sensor=direct.Optics()
    net=None
    if mode=='dqn':
        if path=='initial':
            net=direct.net_at(INITIAL)
        else:
            net=direct.ActionQ()
            net.load_state_dict(torch.load(OUT/path,weights_only=True));net.eval()
    r,tr,_=exp.nav.episode(row,flow,team,mode,12,net,exp.nav.SEED+j,action_ticks=ticks,lateral_scale=scale,
            visual_features=sensor if net else None,on_decision=sensor.decided if net else None,
            first_contact_ends=True,training=split=='train',epsilon=eps)
    return dict(index=j,anatomy=row['task']['anatomy'],scene_seed=row['task']['seed'],flow=flow,
        start=row['starts'][i],target=row['targets'][i],ending=r['ending'],safe=r['safe'],time_s=r['time_s'],
        arrival_s=r['arrival_s'][i],actions=r['action_counts'][i]),tr


def evaluate(pool,panel,group,setting,mode,path=''):
    file=OUT/f'{group}_{setting}_{mode}_{Path(path).stem}.jsonl'
    if not file.exists():
        rows=[r for r,_ in pool.imap(job,[(p['index'],'test',setting,mode,path,0.) for p in panel],chunksize=2)]
        assert all(all(r[k]==v for k,v in p.items()) for r,p in zip(rows,panel))
        file.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    rows=exp.nav.read(file)
    rank=(sum(r['safe'] for r in rows),-sum(r['ending']=='collision' for r in rows),-np.mean([r['time_s'] for r in rows]))
    print(group,setting,mode,path,rank,flush=True)
    return rank


def main():
    OUT.mkdir(exist_ok=True);torch.manual_seed(138);torch.set_num_threads(1);rng=np.random.default_rng(138)
    with get_context('fork').Pool(14) as pool:
        old=sum((list(x) for x in exp.get_panels()),[])+json.loads((exp.nav.OUT/'flow_observations/new_routes.json').read_text())
        for tag in ['visual_escape','visual_corridor','visual_servo','visual_flow_recovery','direct_optical_dqn']:
            prior=json.loads((exp.nav.OUT/tag/'panels.json').read_text());old+=prior['dev']+prior['confirm']
        dev=prior['dev'];key=lambda r:(r['anatomy'],int(r['start']),int(r['target']))
        used={key(r) for r in old};seeds={int(r['scene_seed']) for r in old}
        path=OUT/'panels.json'
        if not path.exists():
            new=[];j=200000
            while len(new)<640:
                for r in pool.map(exp.route_info,range(j,j+160),chunksize=4):
                    if len(new)<640 and key(r) not in used and r['scene_seed'] not in seeds:
                        new.append(r);used.add(key(r));seeds.add(r['scene_seed'])
                j+=160
            path.write_text(json.dumps(dict(dev=dev,confirm=new)))
        panel=json.loads(path.read_text())
        # A new timing interface proceeds only if, on the common dev panel, it
        # beats the stock rule by at least five arrivals and has fewer collisions.
        stock=exp.nav.read(exp.OUT/'dev_rule_.jsonl')
        required=sum(r['safe'] for r in stock)+5
        max_collisions=sum(r['ending']=='collision' for r in stock)-1
        ranks={s:evaluate(pool,dev,'dev',s,'dqn','initial') for s in SETTINGS}
        good=[s for s,r in ranks.items() if r[0]>=required and -r[1]<=max_collisions]
        if not good:
            (OUT/'selection.json').write_text(json.dumps(dict(dev=ranks,qualified=False,
                criterion=dict(minimum_safe=required,maximum_collisions=max_collisions),confirmation_opened=False),indent=2))
            return
        setting=max(good,key=ranks.get)
        net=copy.deepcopy(direct.net_at(INITIAL));net.base.requires_grad_(False)
        target=copy.deepcopy(net);opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.00035)
        replay=deque(maxlen=4800)
        with (OUT/'training.jsonl').open('w') as log:
            for k in range(0,384,32):
                ck=f'at_{k}.pt';exp.nav.atomic_save(OUT/ck,net.state_dict())
                for r,tr in pool.imap(job,[(42000+j,'train',setting,'dqn',ck,.035) for j in range(k,k+32)],chunksize=1):
                    log.write(json.dumps(r)+'\n');replay.extend(tr)
                log.flush();exp.nav.update(net,target,opt,replay,rng,60)
        exp.nav.atomic_save(OUT/'at_384.pt',net.state_dict())
        ranks={'initial':ranks[setting],**{k:evaluate(pool,dev,'dev',setting,'dqn',k) for k in ('at_192.pt','at_384.pt')}}
        best=max(ranks,key=ranks.get)
        (OUT/'selection.json').write_text(json.dumps(dict(dev=ranks,qualified=True,setting=setting,trained=best,
            primary='paired with rule on identical timing and reference amplitude',
            secondary='original local geometry rule on the same routes'),indent=2))
        for s,arm,ck in [(setting,'dqn',best),('stock','rule',''),(setting,'rule','')]:
            evaluate(pool,panel['confirm'],'confirm',s,arm,ck)
if __name__=='__main__':
    main()
