"""Six RL learners for bounded biplane camera navigation. No simulator truth enters inference."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_option_rollout as sim

exp, cam = sim.exp, sim.cam
OUT = sim.OUT / 'six_variants'
NAMES = ('cql', 'quantile', 'iql', 'option_ppo', 'residual_ppo', 'paired_search')
SEED = 92183
TAUS = (torch.arange(25) + .5) / 25.
INITIAL_SEARCH = np.array([.28, .08, .10, .12, .12, .22])
SEARCH_WIDTH = np.array([.32, .18, .27, .22, .28, .22])
SCALE = .34  # mm; per-coordinate bound on the PPO residual before the common reference limit


class Heads(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(sim.N_FEATURES, 96),nn.LayerNorm(96),nn.SiLU(),
                                   nn.Linear(96, 64),nn.SiLU())
        self.head = nn.Linear(64, {'quantile':100, 'residual_ppo':3}.get(kind,4))
        self.v = nn.Linear(64,1)
        if kind in ('option_ppo','residual_ppo'):
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            if kind == 'option_ppo':
                with torch.no_grad():
                    self.head.bias.copy_(torch.tensor([0., 1.6, -.4, -.4]))
        if kind == 'residual_ppo':
            self.logstd = nn.Parameter(torch.full((3,), -.85))

    def forward(self, x):
        z=self.trunk(x)
        return self.head(z),self.v(z).squeeze(-1)


def load_net(kind,path):
    net=Heads(kind)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net


@lru_cache(maxsize=8)
def frozen(kind,path):
    return load_net(kind,path).eval()


def save_net(net,path):
    tmp=path.with_suffix('.tmp')
    torch.save(net.state_dict(),tmp)
    tmp.replace(path)


def replay():
    data={}
    for file in sorted(sim.OUT.glob('replay_*.npz')):
        with np.load(file) as d:
            for k in d:
                data.setdefault(k,[]).append(d[k])
    return {k:torch.from_numpy(np.concatenate(v)) for k,v in data.items()}


def offline(kind,directory):
    path=directory/'actor.pt'
    if path.exists():
        return path
    if torch.cuda.is_available():
        device=torch.device('cuda', ('cql','quantile','iql').index(kind) % torch.cuda.device_count())
    else:
        device=torch.device('cpu')
    print(kind,'gradient updates on',device,flush=True)
    data={k:t.to(device) for k,t in replay().items()}
    s,a,r,g,ns=[data[k] for k in ('s','a','r','discount','next')]
    net=Heads(kind).to(device)
    target=Heads(kind).to(device)
    target.load_state_dict(net.state_dict())
    opt=torch.optim.AdamW(net.parameters(), lr=.00055)
    if kind=='iql':
        actor=Heads(kind).to(device)
        aopt=torch.optim.AdamW(actor.parameters(),lr=.0003)
    fractions=TAUS.to(device)
    for step in range(4500):
        ix=torch.randint(len(a),(192,),device=device)
        x,act=s[ix],a[ix]
        idx=torch.arange(len(ix),device=device)
        q,v=net(x)
        with torch.no_grad():
            nxt,vn=target(ns[ix])
        if kind=='quantile':
            q=q.reshape(-1,4,25)[idx,act]
            with torch.no_grad():
                selected=net(ns[ix])[0].reshape(-1,4,25).mean(2).argmax(1)
                y=r[ix,None]+g[ix,None]*nxt.reshape(-1,4,25)[idx,selected]
            err=y[:,None,:]-q[:,:,None]
            huber=torch.where(err.abs()<1.,.5*err.square(),err.abs()-.5)
            loss=((fractions[None,:,None]-(err.detach()<0).float()).abs()*huber).mean()
        elif kind=='iql':
            with torch.no_grad():
                chosen_q=target(x)[0][idx,act]
                advantage=chosen_q-v.detach()
                y=r[ix]+g[ix]*vn
            v_error=chosen_q-v
            loss=F.smooth_l1_loss(q[idx,act],y)+(torch.where(v_error>0,.75,.25)*v_error.square()).mean()
            logits=actor(x)[0]
            actor_loss=(F.cross_entropy(logits,act,reduction='none') * (advantage*2.0).clamp(-5,3).exp()).mean()
            aopt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),2.)
            aopt.step()
        else:
            with torch.no_grad():
                best=net(ns[ix])[0].argmax(1)
                y=r[ix]+g[ix]*nxt[idx,best]
            loss=F.smooth_l1_loss(q[idx,act],y)+.18*(q.logsumexp(1)-q[idx,act]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if (step+1)%100==0:
            target.load_state_dict(net.state_dict())
    save_net(actor if kind=='iql' else net,path)
    if kind=='iql':
        save_net(net,directory/'critic.pt')
    return path


class VariantNavigator(sim.Navigator):
    def __init__(self,kind,path,config,explore,index,serial):
        super().__init__('collect' if explore else 'learned',None,0.,np.random.default_rng([SEED,index,serial]))
        self.kind,self.path,self.config,self.explore=kind,path,config,explore
        self.decisions=[]
        self.offset=np.zeros(3)
        self.weights=np.array(config) if kind=='paired_search' else None

    def choose(self,state,rule):
        # For continuous policies the parent option supplies the unmodified reference.
        if self.kind=='paired_search':
            return 1
        net=frozen(self.kind,self.path)
        with torch.inference_mode():
            pred_t,v=net(torch.from_numpy(state))
            pred=pred_t.numpy()
        if self.kind in ('option_ppo','residual_ppo'):
            if self.kind=='option_ppo':
                logits=pred-pred.max()
                p=np.exp(logits)/np.exp(logits).sum()
                a=int(self.rng.choice(len(p),p=p/p.sum())) if self.explore else int(pred.argmax())
                logp=float(np.log(p[a]))
                raw=a
            else:
                std=net.logstd.detach().clamp(-2.,-.20).exp().numpy()
                raw=(self.rng.normal(pred,std) if self.explore else pred).astype(np.float32)
                logp=float((-.5*((raw-pred)/std)**2-np.log(std)-.5*np.log(2*np.pi)).sum())
                self.offset=SCALE*np.tanh(raw)*float(self.config)
                a=1
            if self.explore:
                self.decisions.append((state.copy(),raw,logp,float(v)))
            return a
        scores=pred
        if self.kind=='quantile':
            # Average a fixed fraction of the lower quantiles for risk-sensitive selection.
            quantiles=np.sort(pred.reshape(4,25),axis=1)
            scores=quantiles[:,:int(self.config)].mean(1)
            margin=.10
        else:
            margin=float(self.config)
        best=int(scores.argmax())
        return best if scores[best]-scores[1]>margin else 1

    def transform(self,obs,moves,masks,pos,goal):
        raw=super().transform(obs,moves,masks,pos,goal)
        if self.kind not in ('paired_search','residual_ppo'):
            return raw
        parent=raw[0]
        if self.kind=='residual_ppo':
            offset=self.offset
        else:
            # From two registered silhouettes, finite-difference projected lumen clearance
            # at the parent landing point. Recovery and stride use recent measured progress.
            maps=sim.map_gaps(masks)
            ix,iy,iz=np.rint(13+.8*parent/.12).astype(int).clip(1,25)
            gradients=[]
            for m,j in zip(maps,(iy,iz)):
                gradients.append(np.array([m[j,ix+1]-m[j,ix-1],m[j+1,ix]-m[j-1,ix]])/.24)
            grad=np.array([.5*(gradients[0][0]+gradients[1][0]),gradients[0][1],gradients[1][1]])
            gap=min(maps[0][iy,ix],maps[1][iz,ix])
            w=self.weights
            axis=sim.normalized(obs[:3])
            slow=np.clip((.48-self.rate)/.6,0,1)
            drift=self.prior.drift
            lateral=drift-axis*(axis@drift)
            offset=(w[0]*np.clip((.85-gap)/.85,0,1)*grad + w[1]*grad
                    + w[2]*slow*axis + w[3]*parent - w[4]*lateral - w[5]*slow*drift)
        # All residuals start from a clipped parent move and respect the same original bound.
        # The candidate transform's true reference bound is at least .78; never expand it.
        ref=cam.limited(parent + offset,max(.78,np.linalg.norm(parent)))
        return np.broadcast_to(ref,moves.shape)


def rollout(job):
    row_id, split, kind, path, config, explore, serial=job
    if explore and (split!='train' or kind not in ('residual_ppo','option_ppo')):
        raise ValueError('Policy-gradient exploration is training-only')
    row,team,flow=exp.nav.random_route(row_id,split)
    i=int(team[-1])
    p=VariantNavigator(kind,path,config,explore,row_id,serial)
    geo=float(row['length_mm'][i])
    t=near=0.
    starts=[]

    def transform(*args):
        before=len(p.decisions)
        moves=p.transform(*args)
        if len(p.decisions)>before:
            starts.append((geo,t,near))
        return moves

    def physics(env,info,dist,_):
        nonlocal geo,t,near
        t,geo=float(env.elapsed_s),float(dist[i])
        _,radius,radial,_=env.transport.coordinates(env.positions_mm[i:i+1],env.edges[i:i+1],env.solution)
        gap=float(radius[0]-radial[0]-env.body_radius[i])
        near+=max(0.,.22-gap)/.22*float(info['step_duration_s'])

    r,_,_=exp.nav.episode(row,flow,team,'rule',12,None,exp.nav.SEED+row_id,first_contact_ends=True,
                          image_guidance='forks',active_speed_mm_s=1.50,candidate_transform=transform,
                          on_physics=physics if explore else None)
    ending=r['ending']
    assert r['safe']==(ending=='success') and ending in ('success','collision','timeout','lost')
    rec=dict(index=row_id,scene_seed=row['task']['seed'],anatomy=row['task']['anatomy'],start=row['starts'][i],
             target=row['targets'][i],flow=flow,ending=ending,time_s=r['time_s'],actual_s=r['elapsed_s'],
             decisions=int(p.count.sum()))
    if not explore:
        return rec,{}
    dx=np.diff(np.array(starts+[(geo,t,near)]),axis=0)
    reward=-.40*dx[:,0]-.035*dx[:,1]-.5*dx[:,2]
    reward[-1]+={'success':12.,'timeout':-10.,'lost':-14.,'collision':-14.}[ending]
    gamma=sim.DISCOUNT**(dx[:,1]/.5)
    gamma[-1]=0.
    s,a,logp,v=map(np.asarray,zip(*p.decisions))
    residual=reward+gamma*np.r_[v[1:],0.]-v
    adv=np.zeros_like(residual)
    running=0.
    for j in reversed(range(len(adv))):
        running=residual[j]+gamma[j]*.95*running
        adv[j]=running
    return rec,dict(s=s,a=a,logp=logp.astype('f'),adv=adv.astype('f'),ret=(adv+v).astype('f'))


def ppo(kind, directory, pool, train_rows):
    path=directory/'round_0.pt'
    if not path.exists():
        save_net(Heads(kind),path)
    for round_id in range(1,7):
        next_path=directory/f'round_{round_id}.pt'
        if not next_path.exists():
            rows=train_rows[96*(round_id-1):96*round_id]
            jobs=[(r['index'],'train',kind,str(path),1.,True,round_id) for r in rows]
            episodes=list(pool.map(rollout,jobs,chunksize=1))
            exp.save(directory/f'train_{round_id}.json',[r for r,_ in episodes])
            data={k:torch.from_numpy(np.concatenate([d[k] for _,d in episodes])) for k in episodes[0][1]}
            net=load_net(kind,path)
            opt=torch.optim.AdamW(net.parameters(),lr=.00065)
            adv=data['adv']
            adv=(adv-adv.mean())/adv.std().clamp_min(1.e-6)
            for _ in range(5):
                for j in torch.randperm(len(adv)).split(192):
                    head,values=net(data['s'][j])
                    if kind=='option_ppo':
                        dist=torch.distributions.Categorical(logits=head)
                        logp=dist.log_prob(data['a'][j])
                        entropy=dist.entropy().mean()
                    else:
                        dist=torch.distributions.Normal(head,net.logstd.clamp(-2.,-.2).exp())
                        logp=dist.log_prob(data['a'][j]).sum(1)
                        entropy=dist.entropy().sum(1).mean()
                    ratio=(logp-data['logp'][j]).clamp(-9,9).exp()
                    objective=torch.minimum(ratio*adv[j],ratio.clamp(.86,1.14)*adv[j])
                    loss=-objective.mean()+.25*F.smooth_l1_loss(values,data['ret'][j])-.006*entropy
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),.7)
                    opt.step()
            save_net(net,next_path)
            print(kind,'PPO round',round_id,'real episodes',len(rows),flush=True)
        path=next_path
    return [('r3',directory/'round_3.pt',1.),('r6',directory/'round_6.pt',1.)]


def search(directory,pool,rows):
    # Mirrored parameter-space samples share both routes and stochastic scenes.
    # Rank using paired terminal advantage against identical zero residual (model_3).
    rng=np.random.default_rng(SEED)
    mean=INITIAL_SEARCH.copy()
    elites=[]
    for j in range(3):
        eps=rng.normal(size=(3,len(mean)))
        candidates=[mean.copy()]+[np.clip(mean+sign*SEARCH_WIDTH*(.74**j)*e,-.65,.85)
                                   for e in eps for sign in (1.,-1.)]
        trials=rows[24*j:24*(j+1)]
        file=directory/f'generation_{j}.json'
        if file.exists():
            records=exp.load(file)
        else:
            records=[]
            for weights in [np.zeros_like(mean),*candidates]:
                jobs=[(r['index'],'train','paired_search',None,weights.tolist(),False,0) for r in trials]
                result=[r for r,_ in pool.map(rollout,jobs,chunksize=1)]
                records.append(dict(weights=weights.tolist(),rows=result))
            exp.save(file,records)
        ranking=sorted(records[1:],key=lambda arm:exp.ranking(exp.metrics(records[0]['rows'],arm['rows'])),reverse=True)
        mean=.25*mean+.75*np.mean([arm['weights'] for arm in ranking[:2]],axis=0)
        elites.append(ranking[0]['weights'])
        print('paired_search generation',j+1,exp.metrics(records[0]['rows'],ranking[0]['rows']),flush=True)
    return [('best_g3',None,elites[-1]),('elite_mean',None,mean.tolist())]
