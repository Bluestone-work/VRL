"""Train paired 12-action Double-DQNs and select the reward on validation alone."""
import argparse
import copy
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marl.v3.centerline_actions import ACTION_NAMES, NAVIGATION_ACTION_IDS
from marl.v3.waypoint_dqn import REWARD_COSTS, WARNING_MM, WaypointQ
from scripts.v3.build_crossing_configs import one as crossing_config
from scripts.v3.run_waypoint_pilot import DATA, dataset, rollout, update

IDS = NAVIGATION_ACTION_IDS
SEEDS = (41, 73)
EPSILONS = (.40, .30, .20, .10)
RANK = ['safe_success', 'success', '-conflict', '-T_last_deadline_scored_s',
        '-wall_contact_robot_s', '-obstacle_contact_robot_s']


def line(stream, row):
    stream.write(json.dumps(row) + '\n')
    stream.flush()


def scenario(row, suite):
    return dict(suite=suite, **{k: row[k] for k in ('task', 'base_task_hash', 'anatomy_group',
                                                     'configuration', 'configuration_hash')})


def prepare(pool):
    rng = np.random.default_rng(20261130)
    splits = {}
    for split in ('dev', 'validation', 'test'):
        rows = dataset(split)
        rows = [rows[i] for i in rng.permutation(len(rows))]
        # One ordinary and one distinct crossing task per anatomy in evaluation.
        if split == 'dev':
            crossing = [r for r in rows if r['task']['n_targets'] >= 3][:16]
            used = {r['base_task_hash'] for r in crossing}
            ordinary = [r for r in rows if r['base_task_hash'] not in used][:16]
        else:
            groups = [[r for r in rows if r['task']['anatomy'] == a]
                      for a in sorted({r['task']['anatomy'] for r in rows})]
            crossing = [next(r for r in g if r['task']['n_targets'] >= 3) for g in groups]
            ordinary = [next(r for r in g if r != c) for g, c in zip(groups, crossing)]
        if split == 'validation':
            path = DATA.parent / 'COORDINATION_RESULTS/crossing_configs_validation.jsonl'
            existing = {r['base_task_hash']: r for r in map(json.loads, path.read_text().splitlines())}
            configs = [existing[r['base_task_hash']] for r in crossing]
        else:
            configs = pool.map(crossing_config, crossing)
        if not all(r['log']['found'] for r in configs):
            raise ValueError(f'missing crossing configuration in {split}')
        splits[split] = [item for o, c in zip(ordinary, configs)
                         for item in (scenario(o, 'ordinary'), scenario(c, 'crossing'))]
    hashes = [r['base_task_hash'] for rows in splits.values() for r in rows]
    assert len(hashes) == len(set(hashes))
    return splits


def worker(job):
    row, design, seed, epsilon, weights, training = job
    rule = design == 'rule'
    arm = 'centerline_rule' if rule else ('centerline_train' if training else 'centerline_dqn')
    weights = None if rule else {k: torch.from_numpy(v) for k, v in weights.items()}
    record, transitions = rollout((row, arm, weights, epsilon, seed), action_ids=IDS,
                                  reward_design='contact' if rule else design)
    assert record['configuration_hash'] == row['configuration_hash']
    return dict(record, suite=row['suite'], design=design), transitions


def state(net):
    return {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}


def pick(validation):
    def rank(design):
        rows = [r for r in validation if r['design'] == design]
        return tuple(sum(r[k.lstrip('-')] for r in rows) * (-1 if k.startswith('-') else 1)
                     for k in RANK)
    return max(REWARD_COSTS, key=rank)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--workers', type=int, default=18)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    learners = {}
    for seed in SEEDS:
        for design in REWARD_COSTS:
            torch.manual_seed(seed)
            net = WaypointQ(centerline=True, action_ids=IDS)
            learners[design, seed] = (net, copy.deepcopy(net), torch.optim.Adam(net.parameters(), lr=.001),
                                      [], np.random.default_rng(seed))
    with mp.get_context('fork').Pool(args.workers) as pool:
        splits = prepare(pool)
        (out / 'scenarios.json').write_text(json.dumps(splits))
        protocol = dict(action_ids=IDS, actions=[ACTION_NAMES[i] for i in IDS], seeds=SEEDS,
                        reward_weights_contact_warning=REWARD_COSTS, warning_mm=WARNING_MM, epsilons=EPSILONS,
                        episodes_per_round=8, updates_per_round=240, batch_size=64, discount_per_control_step=.995,
                        rank_validation_lexicographic=RANK, checkpoint='last round only', test='all arms, no reselection',
                        selection_averaging='equal weight across both seeds and both suites, paired cases',
                        task_counts={k: len(v) for k, v in splits.items()})
        (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        with (out / 'training.jsonl').open('w') as log:
            for epoch, epsilon in enumerate(EPSILONS):
                weights = {k: state(v[0]) for k, v in learners.items()}
                jobs = [(row, design, seed + 8 * epoch + j, epsilon, weights[design, seed], True)
                        for j, row in enumerate(splits['dev'][8*epoch:8*(epoch+1)]) for design, seed in learners]
                for idx, (record, transitions) in enumerate(pool.imap(worker, jobs)):
                    key = list(learners)[idx % len(learners)]
                    learners[key][3].extend(transitions)
                    line(log, dict(record, seed=key[1], epoch=epoch+1, transitions=len(transitions)))
                for (design, seed), (net, target, opt, replay, rng) in learners.items():
                    update(net, target, opt, replay, rng, 240)
                    torch.save(dict(action_ids=IDS, reward_design=design, seed=seed, epoch=epoch+1,
                                    state_dict=net.state_dict()), out / f'{design}_{seed}.pt')
                print(f'completed training round {epoch+1}/4', flush=True)
        weights = {k: state(v[0]) for k, v in learners.items()}
        for split in ('validation', 'test'):
            keys = [*learners, ('rule', 0)]
            jobs = [(row, design, seed, 0., weights.get((design, seed)), False)
                    for row in splits[split] for design, seed in keys]
            results = []
            with (out / f'{split}.jsonl').open('w') as log:
                for idx, (record, _) in enumerate(pool.imap(worker, jobs)):
                    result = dict(record, seed=keys[idx % len(keys)][1])
                    results.append(result)
                    line(log, result)
            if split == 'validation':
                winner = pick(results)
                (out / 'selection.json').write_text(json.dumps(dict(design=winner, split=split, rank=RANK), indent=2))
                print('validation selection', winner, flush=True)
            print(f'completed {split}: {len(results)} rollouts', flush=True)


if __name__ == '__main__':
    main()
