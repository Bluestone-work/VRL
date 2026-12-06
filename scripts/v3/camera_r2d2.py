"""Sequence-replay recurrent distributional Double Q on the same expert options."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_world_model as wm
from scripts.v3.camera_world_replay import CameraController

rp,OUT=wm.replay,wm.OUT/'recurrent_q'
SEED=82653
WARMUP=8
UNROLL=8
NSTEP=5


class RecurrentQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(wm.WIDTH))
        self.register_buffer('scale',torch.ones(wm.WIDTH))
        self.encoder=nn.Sequential(nn.Linear(wm.WIDTH+4,96),nn.LayerNorm(96),nn.SiLU())
        self.memory=nn.GRU(96,96,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,75))

    def forward(self,x,h=None):
        current=((x[:,:,:wm.WIDTH]-self.center)/self.scale).clamp(-8,8)
        inputs=torch.cat((current,x[:,:,-4:]),2)
        memory,h=self.memory(self.encoder(inputs),h)
        return self.head(memory).reshape(*x.shape[:2],3,25),h


def train():
    OUT.mkdir(exist_ok=True)
    file=OUT/'model.pt'
    if file.exists():
        return
    torch.manual_seed(SEED)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    d=wm.read(device)
    held=rp.exp.load(wm.OUT/'prediction_audit.json')['hold_indices']
    keep=~torch.isin(d['route'],torch.tensor(held,device=device))
    d={k:v[keep] for k,v in d.items()}
    n=len(d['a'])
    end_np=np.flatnonzero(d['event'].cpu().numpy())
    lengths=np.diff(np.r_[-1,end_np])
    ends=torch.tensor(np.repeat(end_np,lengths),device=device)
    starts=torch.tensor(np.repeat(np.r_[0,end_np[:-1]+1],lengths),device=device)
    assert n==len(ends) and (d['route'][starts]==d['route'][ends]).all()
    net=RecurrentQ().to(device)
    net.center.copy_(d['x'][:,:wm.WIDTH].mean(0))
    net.scale.copy_(d['x'][:,:wm.WIDTH].std(0).clamp_min(.075))
    target=RecurrentQ().to(device)
    target.load_state_dict(net.state_dict())
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.002)
    reward=d['dense']+torch.tensor(wm.BONUS,device=device)[d['event']]
    discount=rp.sim.DISCOUNT**(d['duration']/.5)*(d['event']==0)
    priorities=torch.ones(n,device=device)
    taus=wm.TAUS.to(device)
    offsets=torch.arange(-WARMUP,UNROLL+NSTEP,device=device)
    seq=torch.arange(UNROLL,device=device)[None,:]
    B=64
    row=torch.arange(B,device=device)[:,None]
    for it in range(2600):
        prob=priorities.pow(.55)
        anchor=torch.multinomial(prob,B,replacement=True)
        lo,hi=starts[anchor,None],ends[anchor,None]
        requested=anchor[:,None]+offsets
        ix=requested.maximum(lo).minimum(hi)
        rates=(prob[anchor]/prob.sum()*n).pow(-(.4+.6*it/2600))
        rates=rates/rates.max()
        # Pack left-shortened prefixes by their real length. Missing burn-in time
        # corresponds to a reset hidden state, not repeated observations.
        valid=(requested>=lo)&(requested<=hi)
        with torch.no_grad():
            states=[]
            for network in (net,target):
                h=torch.zeros(1,B,96,device=device)
                for j in range(WARMUP):
                    _,candidate=network(d['x'][ix[:,j:j+1]],h)
                    h=torch.where(valid[:,j][None,:,None],candidate,h)
                states.append(h)
        predictions,_=net(d['x'][ix[:,WARMUP:]],states[0])
        with torch.no_grad():
            tq,_=target(d['x'][ix[:,WARMUP:]],states[1])
            future=predictions[:,NSTEP:NSTEP+UNROLL].mean(3).argmax(2)
            nextq=tq[row,seq+NSTEP,future]
            total=torch.zeros(B,UNROLL,device=device)
            g=torch.ones_like(total)
            for t in range(NSTEP):
                z=ix[:,WARMUP+t:WARMUP+t+UNROLL]
                total+=g*reward[z]
                g*=discount[z]
            y=total[:,:,None]+g[:,:,None]*nextq
        curr=ix[:,WARMUP:WARMUP+UNROLL]
        pred=predictions[row,seq,d['a'][curr]]
        err=y[:,:,None,:]-pred[:,:,:,None]
        huber=F.huber_loss(err,torch.zeros_like(err),reduction='none',delta=1.)
        qloss=((taus[None,None,:,None]-(err.detach()<0).float()).abs()*huber).mean((2,3))
        mask=valid[:,WARMUP:WARMUP+UNROLL].float()
        loss=(rates*(qloss*mask).sum(1)/mask.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        with torch.no_grad():
            e=(y.mean(2)-pred.mean(2)).abs()*mask
            priorities[anchor]=(.85*e.amax(1)+.15*e.sum(1)/mask.sum(1)+.05).clamp_max(25.)
        if (it+1)%100==0:
            target.load_state_dict(net.state_dict())
    torch.save(net.cpu().state_dict(),file.with_suffix('.tmp'))
    file.with_suffix('.tmp').replace(file)
    print('fit recurrent critic',n,flush=True)


@lru_cache(maxsize=1)
def frozen():
    net=RecurrentQ()
    net.load_state_dict(torch.load(OUT/'model.pt',map_location='cpu',weights_only=True))
    return net.eval()


def episode(job):
    index,split,quantiles=job
    row,team,flow=rp.exp.nav.random_route(index,split)
    i=int(team[-1])
    hidden=None
    @torch.inference_mode()
    def choose(x):
        nonlocal hidden
        pred,hidden=frozen()(torch.from_numpy(x[None,None]),hidden)
        value=pred[0,0].sort(1).values[:,:quantiles].mean(1)
        best=int(value.argmax())
        return best if value[best]-value[0]>.1 else 0
    policy=CameraController(choose)
    result,_,_=rp.exp.nav.episode(row,flow,team,'rule',12,None,rp.exp.nav.SEED+index,
                        first_contact_ends=True,image_guidance='forks',active_speed_mm_s=1.5,
                        candidate_transform=policy.transform)
    assert result['safe']==(result['ending']=='success')
    return dict(index=index,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
                target=row['targets'][i],flow=flow,ending=result['ending'],actual_s=result['elapsed_s'],
                time_s=result['time_s'],decisions=policy.count,options=policy.option_counts.tolist(),switches=policy.switches)


def main():
    import csv,time
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from scripts.v3.report_camera_residual import paired
    rp.cam.single_thread()
    OUT.mkdir(exist_ok=True)
    cases=rp.exp.load(wm.OUT/'cases.json')
    rp.cam.fix_json(OUT/'protocol.json',dict(source=rp.cam.digest(__file__),seed=SEED,method='R2D2-inspired recurrent distributional Double Q, offline sequence replay, GRU, trajectory-bounded burn-in and unroll, prioritized five-step returns.',
        recurrent_burn_in=WARMUP,unroll=UNROLL,n_step=NSTEP,quantiles=[8,25],data_and_panel=rp.cam.digest(wm.OUT/'protocol.json'),
        training='Exact world-model training routes, held-out trajectories excluded. Two risk settings selected vs QR on the same 256 validation routes.',
        primary='Exploratory recurrent vs frozen QR and vs same-data feedforward Q. Holm across these comparisons. Same 768-route test as world-model experiment.'))
    train()
    val=rp.exp.load(rp.sim.OUT/'cohorts.json')['validation']
    old=rp.prior.old.checked(rp.exp.load(rp.v.OUT/'quantile/val_candidate_0.json'),val)
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context('spawn'),initializer=rp.cam.single_thread) as pool:
        def evaluate(rows,q,name):
            dest=OUT/(name+'.json')
            if not dest.exists():
                data=list(pool.map(episode,[(r['index'],'test',q) for r in rows],chunksize=1))
                rp.exp.save(dest,rp.prior.old.checked(data,rows))
            return rp.prior.old.checked(rp.exp.load(dest),rows)
        scores={str(k):rp.exp.metrics(old,evaluate(val,k,f'validation_{k}')) for k in (8,25)}
        best=max(scores,key=lambda k:rp.exp.ranking(scores[k]))
        rp.cam.fix_json(OUT/'selection.json',dict(selected=best,validation=scores,weights=rp.cam.digest(OUT/'model.pt')))
        print('frozen recurrent',best,scores,flush=True)
        result=evaluate(cases,int(best),'test')
    while not (wm.OUT/'summary.json').exists():
        time.sleep(8)
    controls={k:rp.prior.old.checked(rp.exp.load(wm.OUT/'test'/(k+'.json')),cases) for k in ('qr','q_only','ppo','world')}
    tables={k:paired(v,result) for k,v in controls.items()}
    rp.prior.holm({k:tables[k] for k in ('qr','q_only')})
    rp.exp.save(OUT/'summary.json',tables)
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        data={**controls,'recurrent':result}
        writer.writerow([*rp.exp.ID,*[k+'_'+m for k in data for m in ('ending','actual_s')]])
        for i,r in enumerate(result):
            writer.writerow([*(r[k] for k in rp.exp.ID),*(v[i][m] for v in data.values() for m in ('ending','actual_s'))])
    m=tables['qr']
    doc=['# 带记忆的分位数 Q 学习','',
         '该候选采用 R2D2 的序列回放思路，使用 GRU、优先级回放、五步回报及分位数价值。每段序列在同一回合内先用至多八步恢复记忆，再对至多八步学习。执行时保留整个回合的隐状态。离线训练集与世界模型相同。','',
         f"预先登记的两个风险设置在 256 条验证路线上选定低端 {best}/25 个分位数评分。在 768 条测试路线上，相对冻结 QR-DQN 安全到靶从 {m['before']} 变为 {m['safe']}。救回 {m['rescues']} 条、丢失 {m['losses']} 条，配对区间为 {m['ci95_pp'][0]:+.2f} 至 {m['ci95_pp'][1]:+.2f} 个百分点，双侧精确 McNemar p 为 {m['mcnemar_p']:.4g}。",'',
         '[完整比较](summary.json) · [逐路线记录](paired_cases.csv) · [验证冻结](selection.json)']
    (OUT/'REPORT.md').write_text('\n'.join(doc)+'\n')


if __name__=='__main__':
    main()
