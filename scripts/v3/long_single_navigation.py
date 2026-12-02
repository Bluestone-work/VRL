"""Online single-cluster DQN and PPO with random routes and a late encounter curriculum."""
import argparse
from collections import Counter, deque
import copy
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marl.v3.junction_guidance import stage_guides
from marl.v3.navigation_controls import OBS_SIZE
from marl.v3.local_flow_observation import WIDTH as FLOW_WIDTH
from marl.v3.scene import BaseTask, target_candidates
from marl.v3.waypoint_ippo import ppo_update
from scripts.v3.full_navigation_episode import episode, model, scene_graph
from scripts.v3.full_navigation_panel import TRAIN_ANATOMIES, TEST_ANATOMIES, PROFILES
from scripts.v3.run_waypoint_pilot import update
from scripts.v3.single_encounters import SINGLE, read, scenario
from scripts.v3.train_single_navigation import check_single

OUT = SINGLE/'long_random'
ARCHIVE = SINGLE/'wall_cases'
ANATOMIES = tuple(dict.fromkeys(TRAIN_ANATOMIES + TEST_ANATOMIES))
FLOWS = tuple(PROFILES)
BUDGET = {'dqn': 2000, 'ppo': 1_000_000}
SEED = 193


@lru_cache(maxsize=1)
def special_cases():
    rows = {r['id']:r for r in json.loads((ARCHIVE/'train_tasks.json').read_text())}
    windows = read(ARCHIVE/'train_windows.jsonl')
    assert all(a['split']=='train' and a['task'] in rows for a in windows)
    return rows,windows


@lru_cache(maxsize=1)
def archived_paths():
    return {(r['task']['anatomy'],a,b) for r in special_cases()[0].values()
            for a,b in zip(r['starts'],r['targets'])}


def test_route(anatomy,start,target):
    key = f'{anatomy}/{start}/{target}'.encode()
    return hashlib.blake2s(key,digest_size=4).digest()[0] < 52


def random_route(index,split):
    # The same training index defines the same scene for both learners.
    offset = 1_000_000 if split=='train' else 9_000_000
    seed = offset+index
    rng = np.random.default_rng([seed,SEED])
    anatomy = ANATOMIES[index % len(ANATOMIES)]
    task = BaseTask(anatomy,seed,2,'dispersed' if index%2 else 'clustered','weak',split=split)
    spec = vars(task)
    scene,graph = scene_graph(json.dumps(spec,sort_keys=True))
    legal = np.concatenate(list(target_candidates(scene.probe).values()))
    targets = scene.targets.tolist()
    i = int(rng.integers(2))
    target = targets[i]
    pool = [int(s) for s in legal if graph.dist[s,target] >= 1. and
            test_route(anatomy,int(s),target)==(split=='test') and
            (split!='test' or (anatomy,int(s),target) not in archived_paths())]
    if not pool:
        # Some short branches have few available stations in one split.
        return random_route(index + 100_000,split)
    start = int(rng.choice(pool))
    starts = [scene.root_station,scene.root_station]
    starts[i] = start
    paths = [graph.path(s,t) for s,t in zip(starts,targets)]
    guides = [stage_guides(graph,path) for path in paths]
    row = dict(task=spec,base=scene.base_task_hash,id=f'{split}_{seed}',kind='single',mode='random',
        starts=starts,targets=targets,length_mm=[float(graph.dist[s,t]) for s,t in zip(starts,targets)],
        paths=paths,keys=[k for k,_ in guides],exit_stations=[ex for _,ex in guides],release_s=[0.,0.],
        up_mm=[sum(graph.dist[a,b] for a,b in zip(p,p[1:]) if graph.depth[b]<graph.depth[a]) for p in paths],
        novel_anatomy=False,reward_design='current_preview')
    return row,f'single{i}',FLOWS[int(rng.integers(len(FLOWS)))]


def rollout(job):
    method,weights,index,use_special,epsilon,limit,split = job[:7]
    flow_mode=job[7] if len(job)==8 else None
    rng = np.random.default_rng([SEED,index,37])
    if use_special:
        rows,windows = special_cases()
        anchor = windows[int(rng.integers(len(windows)))]
        team,flow = anchor['team'],anchor['flow']
        row = scenario(rows[anchor['task']],team,anchor['variant'])
        assert row is not None
    else:
        row,team,flow = random_route(index,split)
    kwargs = {}
    if method=='frozen_wall':
        from scripts.v3.train_wall_policy import WallPolicy
        lock = json.loads((ARCHIVE/'selected.json').read_text())
        net = WallPolicy(lock['version'],lock['margins'][lock['version']])
        def clock(t,*args):
            net.control_step = round(t/.1)+1
        kwargs = dict(on_wall_view=net.observe,on_command=clock)
        engine = 'bounded_dqn'
    elif method=='rule':
        net,engine = None,method
    else:
        net,engine = model(method,12,flow_mode=flow_mode),method
        net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
        net.eval()
    r,data,_ = episode(row,flow,team,engine,12,net,SEED+index,training=split=='train',
                       epsilon=epsilon,max_steps=limit,first_contact_ends=True,flow_mode=flow_mode,**kwargs)
    check_single(r)
    i = int(team[-1])
    r.update(method=method,index=index,scene_seed=row['task']['seed'],start=row['starts'][i],target=row['targets'][i],
             length_mm=row['length_mm'][i],special=bool(use_special))
    assert r['success']==r['safe']==(r['ending']=='success')
    if r['ending']=='budget_cut':
        assert method=='ppo' and limit==r['steps']
        data=[]  # No artificial terminal or return from this incomplete episode is trained.
    return r,data


class LateExamples:
    """Counterfactual action preferences and two-second risk supervision, training split only."""
    def __init__(self,flow_mode=None):
        d = np.load(ARCHIVE/'training_set.npz')
        self.x = torch.from_numpy(d['history'][:,:,:OBS_SIZE].copy())
        self.safe = torch.from_numpy(d['safe'])
        self.risk = torch.from_numpy((d['local_wall_s']>0).astype(np.float32))
        self.ah = torch.from_numpy(np.load(ARCHIVE/'approaches.npz')['history'][:,:,:OBS_SIZE].copy())
        if flow_mode is not None:
            # Archived histories have no time-aligned flow observations.
            self.x=nn.functional.pad(self.x,(0,FLOW_WIDTH))
            self.ah=nn.functional.pad(self.ah,(0,FLOW_WIDTH))
        approaches = read(ARCHIVE/'approaches.jsonl')
        assert all(r['task'] in special_cases()[0] for r in approaches)
        self.action = torch.tensor([a['action'] for a in approaches])
        self.ay = torch.tensor([a['wall_next_2s'] for a in approaches],dtype=torch.float)
        self.order = {}
        self.used = {'windows':set(),'approaches':set()}

    def take(self,key,length,count,rng):
        queue = self.order.setdefault(key,deque())
        while len(queue)<count:
            queue.extend(rng.permutation(length))
        ix = [queue.popleft() for _ in range(count)]
        self.used[key].update(ix)
        return ix

    def fit(self,method,net,head,opt,rng,count):
        for _ in range(count):
            ix = self.take('windows',len(self.x),48,rng)
            j = self.take('approaches',len(self.ah),96,rng)
            x = torch.cat([self.x[ix], self.ah[j]])
            mask = torch.ones(len(x),12,dtype=torch.bool)
            encoded = net.encoder(x)[0][:,-1]
            z = net.fusion(torch.cat([encoded,mask.float()],1))
            risk = head(z)
            observed = risk[len(ix):].gather(1,self.action[j,None]).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(risk[:len(ix)],self.risk[ix])
            loss += nn.functional.binary_cross_entropy_with_logits(observed,self.ay[j])
            safe = self.safe[ix]
            choices = safe.any(1) & ~safe.all(1)
            if choices.any():
                logits = (net.actor if method=='ppo' else net.advantage)(z[:len(ix)])[choices]
                # Any action that safely reaches the target is acceptable.
                logp = logits.log_softmax(-1).masked_fill(~safe[choices],-torch.inf)
                loss -= logp.logsumexp(-1).mean()
            opt.zero_grad()
            (.12*loss).backward()
            nn.utils.clip_grad_norm_(list(net.parameters())+list(head.parameters()),.5)
            opt.step()


def atomic_save(path,data):
    tmp = path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)


def weights(net):
    return {k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}


def train(method,workers,*,save_at=(),flow_mode=None):
    root = OUT/method
    root.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net=model(method,12,flow_mode=flow_mode)
    target=copy.deepcopy(net)
    head=nn.Linear(64,12)
    opt=torch.optim.Adam(list(net.parameters())+list(head.parameters()),lr=.0003 if method=='ppo' else .0007)
    replay=deque(maxlen=16_384)
    examples=None
    n=steps=decisions=learned=updates=aux=batch=0
    late=False
    logpath=root/'episodes.jsonl'
    checkpoint=root/'resume.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,weights_only=False,map_location='cpu')
        n,steps,decisions,learned,updates,aux,batch,late=state['counts']
        for obj,key in ((net,'net'),(head,'head'),(target,'target'),(opt,'opt')):
            obj.load_state_dict(state[key])
        rng.bit_generator.state=state['rng']
        replay=state['replay']
        if late:
            examples=LateExamples(flow_mode)
            examples.order,examples.used=state['example_state']
        with logpath.open('rb+') as f:
            f.truncate(state['log_bytes'])
    measure=lambda: n if method=='dqn' else steps
    budget=BUDGET[method]
    with get_context('fork').Pool(workers) as pool, logpath.open('a' if checkpoint.exists() else 'w') as log:
        while measure()<budget:
            if not late and measure()>=int(.8*budget):
                atomic_save(root/'before_special.pt',net.state_dict())
                late=True
                examples=LateExamples(flow_mode)
            batch+=1
            if method=='dqn':
                count=min(24,(budget if late else int(.8*budget))-n)
                cap=None
            else:
                # The maximum native episode duration is 120 s with 0.1 s per tick.
                # Reserve that many ticks per worker near the absolute budget boundary.
                remaining=budget-steps
                count=min(36,max(1,remaining//1201))
                cap=remaining if remaining<1201 else None
            snapshot=weights(net)
            eps=max(.04,.75*(1-min(1.,n/1400))) if method=='dqn' else 0.
            jobs=[(method,snapshot,k,late and k%2==1,eps,cap,'train',flow_mode) for k in range(n,n+count)]
            output=pool.map(rollout,jobs,chunksize=1)
            batches=[]
            for r,data in output:
                r['phase']='mixed' if late else 'random'
                log.write(json.dumps(r)+'\n')
                n+=1
                steps+=r['steps']
                decisions+=r['learning_decisions']
                if len(data):
                    learned+=r['learning_decisions']
                    if method=='dqn':
                        replay.extend(data)
                    else:
                        batches.append(data)
            if method=='ppo' and batches:
                updates+=ppo_update(net,opt,batches,rng,epochs=4,batch_size=128,clip=.2,entropy_weight=.01)
            if method=='dqn':
                k=max(1,sum(r['learning_decisions'] for r,_ in output)//6)
                update(net,target,opt,replay,rng,k)
                updates+=k
            if late:
                k=max(1,round(sum(r['learning_decisions'] for r,_ in output)/100))
                examples.fit(method,net,head,opt,rng,k)
                aux+=k
            log.flush()
            status=dict(method=method,episodes=n,env_steps=steps,decisions=decisions,trained_decisions=learned,
                        updates=updates,aux_updates=aux,batch=batch,phase='mixed' if late else 'random',
                        example_coverage={k:len(v) for k,v in examples.used.items()} if late else {})
            tmp=root/'status.tmp'
            tmp.write_text(json.dumps(status))
            tmp.replace(root/'status.json')
            if measure() in save_at:
                atomic_save(root/f'at_{measure()}.pt',net.state_dict())
            if batch%8==0 or measure()==budget:
                state=dict(net=net.state_dict(),head=head.state_dict(),target=target.state_dict(),opt=opt.state_dict(),
                           rng=rng.bit_generator.state,replay=replay,example_state=(examples.order,examples.used) if late else None,
                           counts=(n,steps,decisions,learned,updates,aux,batch,late),log_bytes=log.tell())
                atomic_save(checkpoint,state)
                if batch==8:
                    atomic_save(root/'early.pt',net.state_dict())
            if batch%10==0:
                print(status,flush=True)
        assert measure()==budget
        assert len(examples.used['windows'])==len(examples.x) and len(examples.used['approaches'])==len(examples.ah)
        atomic_save(root/'final.pt',net.state_dict())
        print('completed',method,n,steps,flush=True)


def evaluate(workers,available_only=False):
    specs=[('rule','rule',None),('frozen_wall','frozen_wall',None)]
    for m in BUDGET:
        for stage in ('early','before_special','final'):
            path=OUT/m/(stage+'.pt')
            if path.exists() or not available_only:
                specs.append((m+'_'+stage,m,path))
    results=[]
    with get_context('fork').Pool(workers) as pool:
        for name,method,path in specs:
            output=OUT/(name+'_test.jsonl')
            if not output.exists():
                snapshot=None
                if path is not None:
                    net=model(method,12)
                    net.load_state_dict(torch.load(path,weights_only=True))
                    snapshot=weights(net)
                jobs=[(method,snapshot,i,False,0.,None,'test') for i in range(192)]
                pending=output.with_suffix('.tmp')
                with pending.open('w') as f:
                    for r,_ in pool.imap(rollout,jobs,chunksize=2):
                        r['policy']=name
                        f.write(json.dumps(r)+'\n')
                pending.replace(output)
            group=read(output)
            assert len(group)==192 and all(r['policy']==name for r in group)
            results.extend(group)
    if len(specs)==8:
        path=OUT/'test.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in results))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['ppo','dqn','evaluate'])
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--available-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=='evaluate':
        evaluate(args.workers,args.available_only)
    else:
        train(args.mode,args.workers)
