"""Fine-tune the previous visual actor with a forward-passage training reward at projected crossings."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import evaluate_camera_history as study

hist,cam,exp,run = study.hist,study.cam,study.exp,study.run
OUT=hist.OUT/'route_reward'


def passage_objective(actor,data):
    seg=data['segments']
    anchor=torch.arange(len(seg),device=seg.device)
    # Arc coordinate zero is the projection of the physical swarm onto the target route.
    # Locate the continuous passage .70 mm ahead, including when this crosses a segment boundary.
    arc=seg[:,:,7]
    lookahead=torch.minimum((arc+seg[:,:,6]).amax(1),torch.full_like(arc[:,0],.70))
    index=(arc<=lookahead[:,None]).sum(1).sub(1).clamp(0,seg.shape[1]-1)
    station=seg[anchor,index,:3]+(lookahead-arc[anchor,index])[:,None]*seg[anchor,index,3:6]
    state=data['state'];base=state[:,14:17];mu,_=actor(data['image'],state)
    ref=base+mu
    ref=ref*(base.norm(dim=1,keepdim=True).clamp_min(.78)/ref.norm(dim=1,keepdim=True).clamp_min(1.e-6)).clamp_max(1.)
    dyn=data['dynamics'];dest=ref+dyn[:,:3];p=torch.zeros_like(ref);v=dyn[:,6:9]
    risk=0.
    for tick in range(1,6):
        u=4.*(dest-p)-.15*v
        v=.18*v+.82*(1.5*dyn[:,9:10]*u/u.norm(dim=1,keepdim=True).clamp_min(1.)+dyn[:,3:6])
        p=p+.1*v
        if tick not in (2,5):
            continue
        delta=p[:,None]-seg[:,:,:3]
        along=(delta*seg[:,:,3:6]).sum(2).clamp_min(0.).minimum(seg[:,:,6])
        radial=(delta-along[:,:,None]*seg[:,:,3:6]).norm(dim=2)
        j=radial.argmin(1)
        r=radial[anchor,j]
        radius=torch.lerp(seg[anchor,j,8],seg[anchor,j,9],along[anchor,j]/seg[anchor,j,6]).clamp_min(.10)
        obst=data['particles']
        sep=(p[:,None]-obst[:,:,:3]-.1*tick*obst[:,:,3:]).norm(dim=2).amin(1)
        risk=risk+(.35 if tick==2 else 1.)*(1.3*r.square()/radius.clamp_min(.25)
                                                +10.*(.20+r-radius).relu().square()+9.*(.39-sep).relu().square())
    return (risk+2.7*(station-p).norm(dim=1)).mean()+.035*mu.square().sum(1).mean()


def train():
    cam.single_thread()
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(75113)
    OUT.mkdir(exist_ok=True)
    files=sorted(cam.OUT.glob('model_data_*.npz'))
    if len(files)!=16:
        raise ValueError('Missing historical model-return training data')
    source=[*files, *sorted(hist.OUT.glob('states_*.npz'))]
    if len(source)!=36:
        raise ValueError('Incomplete training cohort')
    design=dict(start='Frozen model_3',input='Same single-frame camera CNN and physical constraints.',
                training='Original-coordinate views from 1536 previous plus 1920 current training episodes. Five physical ticks. Minimize distance to a passage 0.70 mm ahead on the intended route, plus near-wall and obstacle penalties.',
                teacher='No expert actions. True geometry supplies the reward during training.',
                checkpoints=[6,12,18],selection='By paired rescues minus 1.5 losses against parent on same 256 validation cases; next fresh test cohort reserved.',
                source_sha256=cam.digest(__file__),parent_sha256=cam.digest(hist.PARENT),
                data={p.name:cam.digest(p) for p in source})
    cam.fix_json(OUT/'protocol.json',design)
    if (OUT/'epoch_18.pt').exists():
        return
    arrays={}
    for file in source:
        with np.load(file) as chunk:
            for name in ('image','state','segments','dynamics','particles'):
                field={'dynamics':'dyn','particles':'obstacles'}.get(name,name) if file.parent==hist.OUT else name
                x=chunk[field]
                if name=='image':
                    x=x[:,:2]
                elif name=='state':
                    x=x[:,:cam.WIDTH]
                arrays.setdefault(name,[]).append(x)
    data=run.tensors({k:np.concatenate(v) for k,v in arrays.items()},device)
    actor=hist.initialize(False).to(device)
    opt=torch.optim.AdamW(actor.parameters(),lr=.00018)
    for epoch in range(1,19):
        for idx in torch.randperm(len(data['state']),device=device).split(384):
            opt.zero_grad()
            loss=passage_objective(actor,{k:x[idx] for k,x in data.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
            opt.step()
        if epoch in (6,12,18):
            run.save_weights(actor,OUT/f'epoch_{epoch}.pt')
            print('trained',epoch,flush=True)


def evaluate(pool,rows,group,filename):
    sub=OUT/group
    sub.mkdir(exist_ok=True)
    path=sub/(filename.stem+'.json')
    if not path.exists():
        jobs=[(r['index'],'test','actor',str(filename),0) for r in rows]
        exp.save(path,[r for r,_ in pool.map(cam.run_episode,jobs,chunksize=2)])
    data=exp.load(path)
    assert all(all(r[k]==p[k] for k in exp.ID) for r,p in zip(data,rows,strict=True))
    return data


def fresh(pool):
    used=run.panels.blocklists()
    older=(sum(exp.load(cam.OUT/'cohorts.json').values(),[])+sum(exp.load(hist.OUT/'cohorts.json').values(),[])
           +exp.load(cam.OUT/'replication/cases.json')+exp.load(exp.OUT/'replication/cases.json'))
    for r in older:
        for key,seen in zip(run.panels.KEY,used):
            seen.add(key(r))
    path=OUT/'new_routes.json'
    if path.exists():
        rows=exp.load(path)
        for key,seen in zip(run.panels.KEY,used):
            keys={key(r) for r in rows}
            if len(keys)!=768 or keys & seen:
                raise ValueError('Route overlap in confirmation panel')
        return rows
    rows=[];j=5791000
    while len(rows)<768:
        for r in pool.map(exp.route_info,range(j,j+192),chunksize=3):
            if any(key(r) in seen for key,seen in zip(run.panels.KEY,used)):
                continue
            rows.append(r)
            for key,seen in zip(run.panels.KEY,used):
                seen.add(key(r))
            if len(rows)==768:
                break
        j+=192
    exp.save(path,rows)
    return rows


def main():
    train()
    with ProcessPoolExecutor(max_workers=14,initializer=cam.single_thread) as pool:
        test=fresh(pool)
        val=exp.load(hist.OUT/'cohorts.json')['validation']
        base=exp.load(hist.OUT/'validation/parent.json')
        stat={}
        for epoch in (6,12,18):
            model=OUT/f'epoch_{epoch}.pt'
            stat[model.stem]=exp.metrics(base,evaluate(pool,val,'validation',model))
        name=max(stat,key=lambda k:exp.ranking(stat[k]))
        weight=OUT/(name+'.pt')
        cam.fix_json(OUT/'selection.json',dict(selected=name,validation=stat,weight_sha256=cam.digest(weight),
                     cohort_sha256=cam.digest(OUT/'new_routes.json')))
        print('passage selection',name,stat[name],flush=True)
        baseline=evaluate(pool,test,'test',hist.PARENT)
        actor=evaluate(pool,test,'test',weight)
    r=study.paired(baseline,actor)
    exp.save(OUT/'summary.json',r)
    print('passage confirmation',r,flush=True)


if __name__=='__main__':
    main()
