"""Isolate the QR-DQN selector with the visual PPO and route held fixed."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_world_replay as rp
from scripts.v3.report_camera_residual import paired

OUT = rp.OUT/'passage_ablation'
PANEL = rp.OUT/'counterfactual_gate'
ARMS = ('mix','fixed_mix','passage','pursuit')
FORWARD, DEFAULT, CORRIDOR, ADVANCE = range(4)


class PassageMix:
    """Identical cameras, steering, 2 independently clipped expert moves and equal blending."""
    def __init__(self):
        self.steering = rp.exp.Steering(rp.cam.PRIOR)
        self.actors = [rp.cam.network(str(path)) for path in (rp.sim.PASSAGE, rp.PPO)]

    @torch.inference_mode()
    def transform(self, obs, moves, masks, pos, goal):
        options = self.steering.transform(obs,moves,masks,pos,goal)
        base = options[rp.cam.visual_choice(obs,options)]
        image, state = rp.cam.observe(obs,masks,base,self.steering.drift)
        image, state = torch.from_numpy(image[None]),torch.from_numpy(state[None])
        limit = max(.78,np.linalg.norm(base))
        def action(net):
            residual,_ = net(image,state)
            return rp.cam.limited(base+residual.numpy()[0],limit)
        passage,ppo = map(action,self.actors)
        return np.broadcast_to(.5*(passage+ppo),moves.shape)


def trial(job):
    case,arm = job
    index = case['index']
    if arm == 'passage':
        rec,_ = rp.cam.run_episode((index,'test','actor',str(rp.sim.PASSAGE),0))
    else:
        row,team,flow = rp.exp.nav.random_route(index,'test')
        i = int(team[-1])
        controller = rp.CameraController(lambda _:1) if arm=='mix' else PassageMix() if arm=='fixed_mix' else None
        options, stamps = [], []
        def decision(now,cluster,h,action,stage):
            options.append(controller.qr_option)
            stamps.append(now)
        r,_,_ = rp.exp.nav.episode(row,flow,team,'rule',12,None,rp.exp.nav.SEED+index,
            first_contact_ends=True, image_guidance='pursuit' if arm=='pursuit' else 'forks', active_speed_mm_s=1.50,
            candidate_transform=controller.transform if controller is not None else None,
            on_decision=decision if arm=='mix' else None)
        assert r['safe'] == (r['ending']=='success')
        rec = dict(index=index,anatomy=row['task']['anatomy'],scene_seed=row['task']['seed'],
                   start=row['starts'][i],target=row['targets'][i],flow=flow,
                   actual_s=r['elapsed_s'],time_s=r['time_s'],ending=r['ending'])
        if arm=='mix':
            dwell=np.diff([*stamps,r['elapsed_s']])
            assert len(options)==controller.count and stamps[0]==0 and np.all(dwell>0)
            rec.update(counts=np.bincount(options,minlength=4).tolist(),
                       dwell_s=np.bincount(options,weights=dwell,minlength=4).tolist())
    rp.prior.old.checked([rec],[case])
    return rec


def main():
    rp.cam.single_thread()
    cases=rp.exp.load(PANEL/'route_sets.json')['test']
    assert len(cases)==768
    previous=[row['mix'] for file in sorted((PANEL/'test').glob('paired_*.json')) for row in rp.exp.load(file)]
    rp.prior.old.checked(previous,cases)
    OUT.mkdir(exist_ok=True)
    rp.cam.fix_json(OUT/'protocol.json',dict(design='Post-hoc fixed previously evaluated GIF panel. All 768 routes. No fitting.',
        primary='mix vs fixed_mix: isolate only the QR-DQN selector, same PPO and equal weights. Exact two-sided McNemar and 50000 paired bootstrap draws.',
        secondary='mix vs passage alone. Known-map pursuit 0.70 mm plus original local avoidance, privileged descriptive benchmark.',
        gif=8154756, arms=ARMS, panel=rp.cam.digest(PANEL/'route_sets.json'),implementation=rp.cam.digest(__file__),
        source_weights={str(path):rp.cam.digest(path) for path in (rp.sim.PASSAGE,rp.PPO,rp.QR,rp.sim.PARENT)},
        occupancy='Reference updates and elapsed simulation time on all actual mix trajectories.'))
    jobs=[(c,a) for c in cases for a in ARMS]
    saved=[]
    with ProcessPoolExecutor(max_workers=19,initializer=rp.cam.single_thread) as pool:
        result=iter(pool.map(trial,jobs,chunksize=1))
        for i,c in enumerate(cases):
            row={k:next(result) for k in ARMS}
            current=row['mix']; old=previous[i]
            assert all(current[k]==old[k] for k in ('ending','actual_s','time_s'))
            if sum(current['counts'][1:])==0:
                assert all(current[k]==row['fixed_mix'][k] for k in ('ending','actual_s','time_s'))
            saved.append(row)
            if (i+1)%64==0:print('paired routes',i+1,flush=True)
    rp.exp.save(OUT/'rows.json',saved)
    by_arm={a:[r[a] for r in saved] for a in ARMS}
    metrics={a:paired(by_arm['mix'],by_arm[a]) for a in ARMS}
    usage=sum((np.array(r['mix']['counts']) for r in saved))
    times=sum((np.array(r['mix']['dwell_s']) for r in saved))
    gif=next(r for r in saved if r['mix']['index']==8154756)
    contrasts={a:paired(by_arm[a],by_arm['mix']) for a in ('fixed_mix','passage','pursuit')}
    rp.exp.save(OUT/'summary.json',dict(metrics=metrics,with_selector=contrasts,counts=usage.tolist(),
        dwell_s=times.tolist(),always_forward=sum(sum(r['mix']['counts'][1:])==0 for r in saved),gif=gif))
    with (OUT/'paired_routes.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow([*rp.exp.ID,*[f'{a}_{k}' for a in ARMS for k in ('ending','actual_s')],
                                     *[f'{a}_ref_updates' for a in rp.sim.NAMES],*[f'{a}_s' for a in rp.sim.NAMES]])
        for r in saved:w.writerow([*(r['mix'][k] for k in rp.exp.ID),*(r[a][k] for a in ARMS for k in ('ending','actual_s')),
                                   *r['mix']['counts'],*r['mix']['dwell_s']])
    print('complete',metrics['fixed_mix']['safe'],flush=True)


if __name__=='__main__':
    main()
