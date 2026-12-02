"""Evaluate original IPPO, guarded pursuit and other classical local controllers on the paired V3 panel."""
import argparse
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.dyn_predictor import DynFeatures
from marl.lysis_baselines import PacNMPC
from marl.sb3_curriculum import ObstacleBelief
from scripts.benchmark_lysis import AdaptiveSettleGuard
from scripts.train_sb3_curriculum import CurriculumVascularEnv
from scripts.train_sb3_ippo import IPPOAgentVecEnv, load_navigation_ppo
from scripts.v3.long_centerline_dqn import SHORT, LONG
from scripts.v3.run_waypoint_pilot import BaseTask, SceneBuilder, config_from, METRICS, run_configuration

MODELS = ROOT/'research/COMPARISON_20261125/models'
ARMS = [('pursuit', 0), ('adaptive_pursuit', 0), ('pac_nmpc', 0), *[('ippo', s) for s in (41,42,43)]]
EXTRA = ('obstacle_contact_robot_s','obstacle_collision_events','target_coverage',
         'wall_projection_rewrite_steps','shield_intervention_steps')


@lru_cache(maxsize=3)
def ippo(seed):
    return load_navigation_ppo(MODELS/f'ippo_s{seed}_final_model.zip',device='cpu')


class IPPOController:
    def __init__(self, ep, ctx, seed):
        self.ctx = ctx
        self.model = ippo(seed)
        self.physical = CurriculumVascularEnv(clusters=ep.n,horizon=ctx['deadline'],curriculum=False,
            reward_mode='navigation',prediction=True,direct_action=True)
        p = self.physical
        p.ep = ep
        p.features = DynFeatures(ep)
        p.previous_images = np.zeros((ep.n,2,32,32),np.float32)
        p.previous_frame = None
        p.belief = ObstacleBelief(ep.n,p.prediction)
        self.adapter = IPPOAgentVecEnv(p,action_set='semantic_reduced',flow_feature=True,safety_parity=True)
        self.counts = np.zeros(self.model.action_space.n,int)

    def __call__(self, ep, est, targets, rule, hold):
        targets = np.where(self.ctx['delivered'], -1, targets)
        active = est.active & ~self.ctx['delivered'] & ~hold
        obs = self.physical.observation_from_estimate(est,targets,rule,hold)
        obs = self.adapter._with_candidates(obs)
        slots = self.model.observation_space['peer_valid'].shape[0]
        if ep.n < slots:
            # Original extractor ignores zero-valid padding in its peer mean.
            obs['peers'] = np.pad(obs['peers'], ((0,0),(0,slots-ep.n),(0,0)))
            obs['peer_valid'] = np.pad(obs['peer_valid'], ((0,0),(0,slots-ep.n)))
        actions,_ = self.model.predict(obs,deterministic=True)
        ids = np.arange(ep.n)
        if not np.all(self.adapter._candidate_valid[ids,actions]):
            raise ValueError('original masked policy selected an invalid command')
        self.counts += np.bincount(actions[active],minlength=len(self.counts))
        cmds = self.adapter._candidate_commands[ids,actions]
        return self.adapter._apply_guards(cmds).reshape(ep.n,3)


def evaluate(job):
    row, method, seed = job
    torch.set_num_threads(1)
    scene=SceneBuilder(BaseTask(**row['task']))
    try:
        config=config_from(row)
        assert scene.base_task_hash==row['base_task_hash'] and config.hash(scene.base_task_hash)==row['configuration_hash']
        controllers=[]
        def factory(ep,ctx):
            if method=='ippo':
                c=IPPOController(ep,ctx,seed)
            elif method=='adaptive_pursuit':
                c=AdaptiveSettleGuard(ep)
            else:
                c=PacNMPC(ep)
            controllers.append(c)
            return c
        summary,_=run_configuration(scene,config,controller_factory=None if method=='pursuit' else factory,
                                    coordination='proposed:swap_only',hold_mode='station')
        result=dict(method=method,seed=seed,suite=row['suite'],anatomy=scene.task.anatomy,n=config.n,
                    task=row['base_task_hash'],configuration_hash=row['configuration_hash'],
                    **{k:summary[k] for k in (*METRICS,*EXTRA)})
        if method=='ippo':
            result['counts']=controllers[0].counts.tolist()
        return result
    finally:
        scene.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=LONG)
    ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    torch.set_num_threads(1)
    splits=json.loads((SHORT/'scenarios.json').read_text())
    jobs=[(r,m,s) for r in splits['test'] for m,s in ARMS]
    protocol=dict(arms=ARMS,split='test',ippo_peer_encoding='masked zero padding to three slots if N<3',
                  ippo_checkpoints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in MODELS.glob('ippo*final_model.zip')},
                  coordination='proposed:swap_only',hold_mode='station',latency_steps=1)
    (args.out/'baseline_protocol.json').write_text(json.dumps(protocol,indent=2))
    with mp.get_context('fork').Pool(args.workers) as pool, (args.out/'baselines.jsonl').open('x') as f:
        for r in pool.imap_unordered(evaluate,jobs):
            f.write(json.dumps(r)+'\n')
            f.flush()


if __name__=='__main__':
    main()
