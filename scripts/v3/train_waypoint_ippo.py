"""Paired 12-action IPPO experiment, sharing the long DQN's data order and waypoint controller."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.waypoint_ippo import IPPOWaypointController, WaypointActorCritic, training_batch, ppo_update
from scripts.v3.long_centerline_dqn import SHORT, LONG, IDS, SEEDS, CHECKPOINTS, RANK, schedule, score, state, line
from scripts.v3.run_waypoint_pilot import BaseTask, SceneBuilder, config_from, METRICS, run_configuration
from scripts.v3.probe_waypoint_reward_obstacles import encounter

OUT = ROOT / 'research/NMI_V3/IPPO_CENTERLINE12'
PPO = dict(epochs=4, batch_size=128, clip=.2, entropy_weight=.01)
GAE = .95
LR = .0003
EXTRA = ('obstacle_contact_robot_s', 'obstacle_collision_events', 'target_coverage',
         'wall_projection_rewrite_steps', 'shield_intervention_steps')


def episode(job):
    row, seed, epoch, sampling_seed, weights, training = job
    torch.set_num_threads(1)
    net = WaypointActorCritic()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    net.eval()
    scene = SceneBuilder(BaseTask(**row['task']))
    try:
        config = config_from(row)
        assert scene.base_task_hash == row['base_task_hash'] and config.hash(scene.base_task_hash) == row['configuration_hash']
        controllers = []
        def factory(ep, ctx):
            controller = IPPOWaypointController(ep, ctx, config, net, training=training, seed=sampling_seed)
            controllers.append(controller)
            return controller

        summary, _ = run_configuration(scene, config, controller_factory=factory,
                                       coordination='proposed:swap_only', hold_mode='station')
        c = controllers[0]
        record = dict(task=scene.base_task_hash, configuration_hash=row['configuration_hash'], anatomy=scene.task.anatomy,
                      suite=row['suite'], n=config.n, seed=seed, epoch=epoch, method='ippo12', action_ids=c.action_ids,
                      candidate_counts=c.choice_counts.tolist(), **{k:summary[k] for k in (*METRICS,*EXTRA)})
        if training:
            record.update(transitions=len(c.transitions), wall_particle_warning_s=c.exposure_s.tolist())
            assert sum(c.choice_counts) == len(c.transitions)
            return record, training_batch(c, GAE)
        return record, None
    finally:
        scene.close()


def probe(job):
    row, seed, layout, out, epoch = job
    net = WaypointActorCritic()
    ck = torch.load(out/f'ippo12_{seed}_r{epoch}.pt', map_location='cpu', weights_only=True)
    assert tuple(ck['action_ids']) == IDS and ck['epoch'] == epoch and ck['seed'] == seed
    net.load_state_dict(ck['state_dict'])
    net.eval()
    def factory(ep, ctx):
        return IPPOWaypointController(ep, ctx, config_from(row), net)
    return encounter((row, 'ippo12', seed, layout, out), controller_factory=factory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    splits = json.loads((SHORT/'scenarios.json').read_text())
    order = schedule(splits['dev'])
    long_protocol = json.loads((LONG/'protocol.json').read_text())
    assert [r['base_task_hash'] for r in order] == long_protocol['training_order']
    protocol = dict(action_ids=IDS, seeds=SEEDS, checkpoints=CHECKPOINTS, reward='combined', rounds=20,
                    episodes_per_round=8, training_order=long_protocol['training_order'],
                    data_source=str(SHORT/'scenarios.json'), network='4 x 26 history, 32 LSTM, mask + 64 ReLU, local actor and critic',
                    gamma_per_control_step=.995, gae_lambda_per_decision=GAE, learning_rate=LR,
                    max_gradient_norm=.5, value_coefficient=.5, optimizer='Adam', **PPO,
                    selection='per seed, validation only, earliest on ties', rank=RANK,
                    evaluation='greedy valid action; previous baselines use identical scenario hashes')
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    learners = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = WaypointActorCritic()
        learners[seed] = (net, torch.optim.Adam(net.parameters(), lr=LR), np.random.default_rng(seed))
    with mp.get_context('fork').Pool(args.workers) as pool:
        with (out/'training.jsonl').open('x') as log, (out/'updates.jsonl').open('x') as learnlog:
            for epoch in range(1,21):
                weights = {s:state(v[0]) for s,v in learners.items()}
                start = 8 * (epoch - 1)
                jobs = [(r,s,epoch,s+start+j,weights[s],True)
                        for j,r in enumerate(order[start:start+8]) for s in SEEDS]
                batches = {s:[] for s in SEEDS}
                for record,batch in pool.imap(episode,jobs):
                    batches[record['seed']].append(batch)
                    line(log,record)
                for s,(net,opt,rng) in learners.items():
                    updates = ppo_update(net,opt,batches[s],rng,**PPO)
                    line(learnlog,dict(epoch=epoch,seed=s,updates=updates,samples=sum(len(b[0]) for b in batches[s])))
                    if epoch in CHECKPOINTS:
                        torch.save(dict(action_ids=IDS,seed=s,epoch=epoch,state_dict=net.state_dict(),
                                        reward_design='combined'),out/f'ippo12_{s}_r{epoch}.pt')
                print(f'completed round {epoch}/20',flush=True)
        frozen = {(s,e):{k:v.numpy() for k,v in torch.load(out/f'ippo12_{s}_r{e}.pt',map_location='cpu',
                    weights_only=True)['state_dict'].items()} for s in SEEDS for e in CHECKPOINTS}
        for split in ('validation','test'):
            jobs = [(r,s,e,s,w,False) for r in splits[split] for (s,e),w in frozen.items()]
            rows = []
            with (out/f'{split}.jsonl').open('x') as log:
                for record,_ in pool.imap(episode,jobs):
                    rows.append(record)
                    line(log,record)
            if split == 'validation':
                selected = {s:max(CHECKPOINTS,key=lambda e: score([r for r in rows if r['epoch']==e and r['seed']==s])) for s in SEEDS}
                (out/'selected.json').write_text(json.dumps(selected,indent=2))
            print(split,'complete',flush=True)
        jobs = [(r,s,layout,out,selected[s]) for r in splits['test'] if r['suite']=='ordinary'
                for s in SEEDS for layout in ('original','near')]
        with (out/'probe.jsonl').open('x') as log:
            for record in pool.imap(probe,jobs):
                line(log,record)


if __name__=='__main__':
    main()
