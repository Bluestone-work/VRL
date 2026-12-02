"""Train a waypoint Double-DQN on dev and evaluate it against paired rule controls."""
import argparse
import copy
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.centerline_actions import ACTION_NAMES, DEFAULT_STRIDE_MM, NAVIGATION_ACTION_IDS, centerline_action_ids
from marl.v3.execute import run_configuration
from marl.v3.scene import BaseTask, SceneBuilder
from marl.v3.vessel_graph import VesselGraph
from marl.v3.waypoint_dqn import REWARD_COSTS, WaypointController, WaypointQ
from scripts.make_nmi_figures_v3 import config_from

DATA = ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS'
METRICS = ('success', 'safe_success', 'T_last_deadline_scored_s', 'conflict',
           'spacing_violation_pair_s', 'wall_contact_robot_s', 'lost_any')


def dataset(split):
    rows = [json.loads(l) for l in (DATA / f'{split}_runs.jsonl').read_text().splitlines()]
    return sorted((r for r in rows if r['arm'] == 'proposed' and 'configuration' in r),
                  key=lambda r: r['base_task_hash'])


def rollout(job, *, stride=None, action_ids=None, adaptive_diagonals=False, reward_design='contact'):
    row, arm, weights, epsilon, seed = job
    centerline = arm.startswith('centerline_')
    if not centerline:
        action_ids = None
        adaptive_diagonals = False
    training = arm in ('train', 'centerline_train')
    torch.set_num_threads(1)
    scene = SceneBuilder(BaseTask(**row['task']))
    try:
        if scene.base_task_hash != row['base_task_hash']:
            raise ValueError('scene mismatch')
        config = config_from(row)
        config.key_path_points = VesselGraph(scene.probe).key_path_points(config, scene.targets)
        policy = None
        if weights is not None:
            policy = WaypointQ(centerline=centerline, action_ids=action_ids)
            policy.load_state_dict(weights)
            policy.eval()
        controllers = []

        def factory(ep, ctx):
            opts = {} if stride is None else {'stride': stride}
            c = WaypointController(ep, ctx, config, policy=policy, epsilon=epsilon, seed=seed, collect=training,
                                   centerline=centerline, action_ids=action_ids, adaptive_diagonals=adaptive_diagonals, reward_design=reward_design, **opts)
            controllers.append(c)
            return c

        s, _ = run_configuration(scene, config, local='waypoint_dqn' if arm == 'dqn' else arm, coordination='proposed:swap_only', hold_mode='station',
                                 controller_factory=factory if training or stride is not None or action_ids is not None or adaptive_diagonals else None, waypoint_policy=policy)
        record = dict(task=row['base_task_hash'], anatomy=row['task']['anatomy'], flow=row['task']['flow_mode'],
                      arm=arm, n=config.n, configuration_hash=config.hash(scene.base_task_hash),
                      **{k: s[k] for k in METRICS})
        if arm != 'pursuit':
            record.update(key_path_points=config.key_path_points, candidate_counts=s['candidate_counts'],
                          intermediate_keys_used=arm != 'waypoint_endpoints')
        record.update({k: s[k] for k in ('obstacle_contact_robot_s', 'obstacle_collision_events',
                                            'target_coverage', 'wall_projection_rewrite_steps', 'shield_intervention_steps')})
        if training:
            record['reward_design'] = reward_design
            if controllers[0].clearance_weight:
                record['wall_particle_warning_s'] = controllers[0].exposure_s.tolist()
        if adaptive_diagonals:
            record['adaptive_counts'] = controllers[0].adaptive_counts
        if action_ids is not None:
            record['action_ids'] = action_ids
        return record, controllers[0].transitions if training else []
    finally:
        scene.close()


def update(net, target, optimizer, replay, rng, steps):
    history, masks, actions, rewards, successor, next_masks, discounts = (
        torch.from_numpy(np.asarray(column)) for column in zip(*replay))
    rewards = rewards.float()
    discounts = discounts.float()
    priorities = np.abs(rewards.numpy()) * .25 + 1.
    for _ in range(steps):
        ids = rng.choice(len(replay), 64, p=priorities / priorities.sum())
        rows = torch.arange(len(ids))
        with torch.no_grad():
            greedy = net(successor[ids], next_masks[ids]).argmax(1)
            expected = rewards[ids] + discounts[ids] * target(successor[ids], next_masks[ids])[rows, greedy]
        predicted = net(history[ids], masks[ids])[rows, actions[ids]]
        loss = torch.nn.functional.smooth_l1_loss(predicted, expected)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        optimizer.step()
        with torch.no_grad():
            for old, new in zip(target.parameters(), net.parameters()):
                old.lerp_(new, .01)
        priorities[ids] = (.25 * rewards[ids].abs() + .75 * (expected - predicted).detach().abs() + 1e-5).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--action-space', choices=('lattice', 'centerline'), default='lattice')
    parser.add_argument('--centerline-action-ids', nargs='+', type=int,
                        help='ordered subset of original centerline IDs, including 0 and 12')
    parser.add_argument('--reward-design', choices=tuple(REWARD_COSTS),
                        help='defaults to combined for the 12-action model and contact otherwise')
    parser.add_argument('--adaptive-diagonals', action='store_true',
                        help='use up to nine choices in low-risk states and the full catalog under risk')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=41)
    args = parser.parse_args()
    centerline = args.action_space == 'centerline'
    action_ids = args.centerline_action_ids
    if centerline and action_ids is None and not args.adaptive_diagonals:
        action_ids = NAVIGATION_ACTION_IDS
    if action_ids is not None:
        if not centerline:
            parser.error('--centerline-action-ids requires --action-space centerline')
        try:
            action_ids = centerline_action_ids(action_ids)
        except ValueError as exc:
            parser.error(str(exc))
    if args.adaptive_diagonals and (not centerline or centerline_action_ids(action_ids) != centerline_action_ids()):
        parser.error('--adaptive-diagonals requires the full centerline catalog')
    twelve_actions = action_ids == NAVIGATION_ACTION_IDS
    reward_design = args.reward_design or ('combined' if twelve_actions else 'contact')
    run_rollout = partial(rollout, action_ids=action_ids, adaptive_diagonals=args.adaptive_diagonals,
                          reward_design=reward_design)
    dev, validation = dataset('dev'), dataset('validation')
    assert not {r['base_task_hash'] for r in dev}.intersection(r['base_task_hash'] for r in validation)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = [dev[i] for i in rng.permutation(len(dev))[:24]]
    # One independently sampled validation task per anatomy, selected before training.
    val = []
    for anatomy in sorted({r['task']['anatomy'] for r in validation}):
        group = [r for r in validation if r['task']['anatomy'] == anatomy]
        val.append(group[rng.integers(len(group))])
    args.out.mkdir(parents=True, exist_ok=False)
    protocol = dict(action_space=args.action_space, reward_design=reward_design, seed=args.seed, dev=[r['base_task_hash'] for r in dev], validation=[r['base_task_hash'] for r in val],
                    batch_size=64, updates_per_round=150, epsilons=[.25, .20, .10], heldout='validation')
    if centerline:
        ids = centerline_action_ids(action_ids)
        protocol.update(adaptive_diagonals=args.adaptive_diagonals, action_ids=ids, action_names=[ACTION_NAMES[i] for i in ids], stride_mm=DEFAULT_STRIDE_MM)
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    net = WaypointQ(centerline=centerline, action_ids=action_ids)
    target = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    replay = []
    with mp.get_context('spawn').Pool(args.workers) as pool:
        with (args.out / 'training.jsonl').open('w') as log:
            for epoch, epsilon in enumerate(protocol['epsilons']):
                weights = net.state_dict() if epoch or twelve_actions else None
                jobs = [(r, 'centerline_train' if centerline else 'train', weights, epsilon, args.seed + j + 8 * epoch)
                        for j, r in enumerate(dev[8 * epoch:8 * (epoch + 1)])]
                # Ordered collection keeps the seeded learner reproducible under parallel execution.
                for row, transitions in pool.map(run_rollout, jobs):
                    replay.extend(transitions)
                    log.write(json.dumps(dict(row, round=epoch + 1, transitions=len(transitions))) + '\n')
                log.flush()
                update(net, target, optimizer, replay, rng, protocol['updates_per_round'])
                print(f'training round {epoch + 1}/3, {len(replay)} transitions', flush=True)
        torch.save(net.state_dict(), args.out / 'policy.pt')
        arms = ('pursuit', 'centerline_rule', 'centerline_dqn') if centerline else ('pursuit', 'waypoint', 'dqn', 'waypoint_endpoints')
        jobs = [(r, arm, net.state_dict() if arm in ('dqn', 'centerline_dqn') else None, 0., args.seed)
                for r in val for arm in arms]
        with (args.out / 'validation.jsonl').open('w') as output:
            for row, _ in pool.imap_unordered(run_rollout, jobs):
                output.write(json.dumps(row) + '\n')
                output.flush()


if __name__ == '__main__':
    main()
