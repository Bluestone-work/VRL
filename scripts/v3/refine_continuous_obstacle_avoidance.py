"""Train and compare three continuous PPO policies on paired camera navigation routes."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from marl.v3.candidate_q import describe_moves
from marl.v3.local_camera import references
from marl.v3.waypoint_dqn import clearance_costs
from scripts.v3 import train_continuous_obstacle_avoidance as old


rp, nav, previous = old.rp, old.nav, old.previous
SEED = 41639
HISTORY = 3
PERIOD = previous.PERIOD
MAX_OFFSET_MM = 1.1
WIDTH = previous.FEATURE_COUNT + 1 + 11
VARIANTS = {'single_frame': (False, False), 'history': (True, False), 'history_safety': (True, True)}


def encode_offset(move):
    move = np.asarray(move, dtype=np.float32) / MAX_OFFSET_MM
    move = rp.cam.limited(move, .92)
    return move / np.sqrt(1. - float(move @ move))


def decode_offset(latent):
    return MAX_OFFSET_MM * latent * (1. + latent.square().sum(dim=-1, keepdim=True)).rsqrt()


class ActorCritic(nn.Module):
    def __init__(self, history):
        super().__init__()
        self.history = history
        self.image = nn.Sequential(
            nn.Conv2d(2, 8, 5, stride=3, padding=2), nn.SiLU(),
            nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
        )
        self.frame = nn.Sequential(nn.Linear(WIDTH, 80), nn.LayerNorm(80), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(48 + 80 * (HISTORY if history else 1), 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU(),
        )
        self.actor = nn.Linear(64, 3)
        self.critic = nn.Linear(64, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, image, states, guide):
        states = states if self.history else states[:, -1:]
        features = torch.cat((self.image(image.float()), self.frame(states).flatten(1)), dim=1)
        hidden = self.trunk(features)
        return guide + self.actor(hidden), self.critic(hidden).squeeze(-1)


@lru_cache(maxsize=4)
def frozen(path, history):
    actor = ActorCritic(history)
    actor.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return actor.eval()


class CameraContext:
    def __init__(self):
        self.guide = rp.CameraController(lambda _: 1)
        self.history = deque(maxlen=HISTORY)
        self.normal = np.array([0., 0., 1.])
        self.goal = None

    def observe(self, obs, masks, pos, goal, candidates=None):
        if candidates is None:
            candidates, self.normal = references(goal - pos, self.normal, 12)
        guide = self.guide.transform(obs, candidates, masks, pos, goal)[0]
        actions, descriptors = previous.candidates(guide, obs) if np.linalg.norm(guide) > 1.e-8 else (
            np.zeros((11, 3)), describe_moves(obs, np.zeros((11, 3)), previous.SPEED, PERIOD, .08))
        image, state = old.observation(obs, masks)
        new_goal = self.goal is None or not np.array_equal(self.goal, goal)
        self.goal = goal.copy()
        if new_goal:
            self.history.clear()
        wall, particle = descriptors[:, 4:6].T
        extras = np.r_[guide, wall[0], particle[0], wall.max(), particle.max(),
                       obs[3:6] - previous.SPEED * obs[6:9], float(new_goal)]
        state = np.r_[state, extras.clip(-4., 4.)].astype(np.float32)
        self.history.append(state)
        states = np.stack([self.history[0]] * (HISTORY - len(self.history)) + list(self.history))
        return image, states, guide, actions, descriptors


def scenario(case, split, count):
    index = case['index']
    row, team, flow = rp.exp.nav.random_route(index, split)
    cluster = int(team[-1])
    rp.prior.old.checked([dict(index=index, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                               start=row['starts'][cluster], target=row['targets'][cluster], flow=flow)], [case])
    if count == 8:
        return row, team, flow
    scene, _ = nav.scene_graph(json.dumps(row['task'], sort_keys=True))
    added, _ = previous.route_particles(scene, row, cluster)
    task = dict(row['task'], obstacles=count)
    challenge, _ = nav.scene_graph(json.dumps(task, sort_keys=True))
    added = added[:, ::2] if count == 28 else added
    layout = np.concatenate((scene.particles, added.reshape(-1, 3)))
    if len(layout) != count or not np.array_equal(scene.geometry, challenge.geometry):
        raise ValueError(f'Changed route geometry for {index}')
    return dict(row, task=task, base=challenge.base_task_hash, challenge_particles_mm=layout), team, flow


def rollout(job):
    case, split, count, mode, variant, weights, serial, std = job
    history, safer = VARIANTS[variant]
    row, team, flow = scenario(case, split, count)
    cluster = int(team[-1])
    context = CameraContext()
    model = frozen(weights, history) if weights is not None else None
    rng = np.random.default_rng([SEED, case['index'], count, serial])
    data = {key: [] for key in ('image', 'states', 'guide', 'action', 'value', 'measurements', 'scale', 'risk')}
    initial = float(row['length_mm'][cluster])
    time, geo, exposure = 0., initial, 0.
    last_visible = last_risk = None
    decisions = visible_count = 0

    def pack(image, states, guide, action):
        for key, value in zip(('image', 'states', 'guide', 'action'), (image, states, guide, action)):
            data[key].append(value)

    def teacher(obs, moves, masks, pos, goal):
        image, states, guide, actions, descriptors = context.observe(obs, masks, pos, goal, moves)
        index = previous.rule_action(descriptors) if descriptors[0, 5] < .40 else 0
        pack(image, states, encode_offset(guide), encode_offset(actions[index]))
        return np.broadcast_to(actions[index], moves.shape)

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        nonlocal decisions, visible_count, last_visible, last_risk
        image, states, guide, _, descriptors = context.observe(obs, masks, pos, goal)
        centre = encode_offset(guide)
        tensors = (torch.from_numpy(row[None]) for row in (image, states, centre))
        mean, value = model(*tensors)
        latent = mean[0]
        decisions += 1
        if obs[21:previous.FEATURE_COUNT:7].any():
            visible_count += 1
            last_visible = time
        risk = descriptors[0, 5] < .55 or descriptors[0, 4] < .14
        if risk:
            last_risk = time
        if mode == 'sample':
            scale = std * (1. if risk else .65)
            latent = latent + torch.from_numpy(rng.normal(0., scale, 3).astype(np.float32))
            pack(image, states, centre, latent.numpy())
            data['value'].append(value.item())
            data['measurements'].append((time, geo, exposure))
            data['scale'].append(scale)
            data['risk'].append(risk)
        return decode_offset(latent).numpy()

    def physics(env, info, distances, _velocity):
        nonlocal time, geo, exposure
        time, geo = float(env.elapsed_s), float(distances[cluster])
        if mode == 'sample':
            _, radius, radial, _ = env.transport.coordinates(
                env.positions_mm[:2], env.edges[:2], env.solution)
            wall, particle = clearance_costs(env, 2, radius - radial - env.body_radius[:2])[:, cluster]
            exposure += info['step_duration_s'] * ((.6 * wall + 1.2 * particle) if safer
                                                   else (.45 * wall + .8 * particle))

    result, _, _ = nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=previous.SPEED,
        candidate_transform=teacher if mode == 'demo' else None,
        reference_policy=policy if mode != 'demo' else None, on_physics=physics,
    )
    ending = result['ending']
    if ending not in old.END_REWARD or result['safe'] != (ending == 'success'):
        raise ValueError(f'Unexpected outcome {ending} on route {case["index"]}')
    if model is not None and decisions != sum(result['action_counts'][cluster]):
        raise ValueError('PPO must supply every decision')
    record = dict(**case, ending=ending, time_s=result['time_s'], actual_s=result['elapsed_s'],
                  wall_s=result['wall_s'], particle_s=result['particle_s'],
                  particle_events=result['particle_events'], decisions=decisions,
                  visible=visible_count, last_visible_s=last_visible, last_risk_s=last_risk,
                  initial_route_mm=initial, remaining_mm=geo, obstacles=count)
    if mode == 'eval':
        return record, None
    batch = {key: np.asarray(data[key]) for key in ('image', 'states', 'guide', 'action')}
    if mode == 'sample':
        duration, distance, cost = np.diff(data['measurements'] + [(time, geo, exposure)], axis=0).T
        if np.any(duration <= 0):
            raise ValueError('Expected one action per positive-duration interval')
        if safer:
            progress = 2. * np.clip(-distance / max(initial, 2.), -.1, .1)
            reward = progress - .04 * duration - cost
            terminal = {'success': 6., 'collision': -7., 'timeout': -3., 'lost': -7.}
            reward[-1] += terminal[ending]
        else:
            reward = np.clip(-.28 * distance, -.75, .75) - .055 * duration - cost
            reward[-1] += old.END_REWARD[ending]
        value = np.asarray(data['value'], dtype=np.float32)
        advantage = old.advantages(reward, value, duration)
        batch.update(advantage=advantage, returns=advantage + value,
                     scale=np.asarray(data['scale'], dtype=np.float32),
                     risk=np.asarray(data['risk'], dtype=np.float32))
        record['reward'] = float(reward.sum())
    return record, batch


def collect(pool, jobs, path=None):
    results = list(pool.map(rollout, jobs, chunksize=1))
    rows, batches = zip(*results)
    rp.prior.old.checked(rows, [job[0] for job in jobs])
    if batches[0] is None:
        return list(rows), None
    batch = {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}
    if path is not None:
        with path.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream, **batch)
        path.with_suffix('.tmp').replace(path)
    return list(rows), batch


def fit(actor, data, device, anchor=None, risk_weight=0.):
    batch = {key: torch.from_numpy(value).to(device) for key, value in data.items()}
    image, states, guide, action = (batch[key] for key in ('image', 'states', 'guide', 'action'))
    ppo = anchor is not None
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1.5e-4 if ppo else 7.e-4)
    n = len(action)
    if ppo:
        with torch.no_grad():
            old_mu, anchor_mu = [], []
            for start in range(0, n, 768):
                i = slice(start, start + 768)
                old_mu.append(actor(image[i], states[i], guide[i])[0])
                anchor_mu.append(anchor(image[i], states[i], guide[i])[0])
            old_mu, anchor_mu = torch.cat(old_mu), torch.cat(anchor_mu)
            sigma = batch['scale'][:, None]
            old_logp = -.5 * ((action - old_mu) / sigma).square().sum(1)
            advantage = batch['advantage']
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1.e-6)
    for _ in range(3 if ppo else 12):
        for i in torch.randperm(n, device=device).split(256):
            mu, value = actor(image[i], states[i], guide[i])
            if ppo:
                logp = -.5 * ((action[i] - mu) / sigma[i]).square().sum(1)
                ratio = (logp - old_logp[i]).clamp(-8., 8.).exp()
                pg = torch.minimum(ratio * advantage[i], ratio.clamp(.86, 1.14) * advantage[i])
                weight = 1. + risk_weight * batch['risk'][i]
                anchor_loss = F.mse_loss(decode_offset(mu), decode_offset(anchor_mu[i]))
                loss = -(weight * pg).sum() / weight.sum() + .25 * F.smooth_l1_loss(
                    value, batch['returns'][i]) + 2. * anchor_loss
            else:
                # Upweight rare teacher departures from the visual navigation guide.
                weight = 1. + 5. * (action[i] - guide[i]).norm(dim=1).clamp(max=1.)
                loss = (weight * (decode_offset(mu) - decode_offset(action[i])).square().mean(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), .65)
            optimizer.step()


def train(pool, out, train_cases, demo_count, batches, device, variants):
    demo_file = out / 'demonstrations.npz'
    if not demo_file.exists():
        cases = train_cases[:demo_count]
        jobs = [(case, 'train', previous.COUNTS[i % 2], 'demo', 'history', None, 0, 0.)
                for i, case in enumerate(cases)]
        rows, demo = collect(pool, jobs, demo_file)
        rp.exp.save(out / 'demonstrations.json', rows)
    else:
        with np.load(demo_file) as archive:
            demo = dict(archive)
    print(f'Demonstrations {len(demo["action"])} decisions', flush=True)
    for serial in range(len(batches) + 1):
        for name in variants:
            history, _ = VARIANTS[name]
            path = out / f'{name}_{serial:02}.pt'
            stats_path = out / f'{name}_{serial:02}_training.json'
            if path.exists() and (serial == 0 or stats_path.exists()):
                continue
            torch.manual_seed(SEED + serial)
            actor = ActorCritic(history).to(device)
            if serial == 0:
                shared = out / 'history_00.pt'
                if history and name != 'history' and shared.exists():
                    actor.load_state_dict(torch.load(shared, map_location=device, weights_only=True))
                else:
                    fit(actor, demo, device)
            else:
                parent = out / f'{name}_{serial-1:02}.pt'
                actor.load_state_dict(torch.load(parent, map_location=device, weights_only=True))
                anchor = ActorCritic(history).to(device)
                anchor.load_state_dict(torch.load(out / f'{name}_00.pt', map_location=device, weights_only=True))
                anchor.eval()
                cases, counts, std = batches[serial - 1]
                jobs = [(case, 'train', counts[i % len(counts)], 'sample', name, parent, serial, std)
                        for i, case in enumerate(cases)]
                print(f'Collecting {name} round {serial} on {len(jobs)} routes', flush=True)
                rows, data = collect(pool, jobs)
                fit(actor, data, device, anchor)
                stat = dict(decisions=len(data['action']), safe=sum(r['ending'] == 'success' for r in rows),
                            collision=sum(r['ending'] == 'collision' for r in rows))
                rp.exp.save(stats_path, dict(**stat, records=rows))
                print(name, serial, stat, flush=True)
            torch.save(actor.state_dict(), path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)


def evaluate(pool, cases, out, tag, variant, weights):
    result = {c: [] for c in previous.COUNTS}
    for start in range(0, len(cases), 96):
        subset = cases[start:start + 96]
        fn = out / f'{tag}_{start:04}.json'
        if not fn.exists():
            jobs = [(case, 'test', c, 'eval', variant, weights, 0, 0.)
                    for case in subset for c in previous.COUNTS]
            rows, _ = collect(pool, jobs)
            rp.exp.save(fn, {c: [r for r in rows if r['obstacles'] == c] for c in previous.COUNTS})
        batch = rp.exp.load(fn)
        for c in previous.COUNTS:
            rows = rp.prior.old.checked(batch[str(c)], subset)
            result[c].extend(rows)
        print(f'{tag} {min(start + 96, len(cases))}/{len(cases)} routes at both densities', flush=True)
    return result


def isolate(rows, split, paths):
    selected = []
    index = 9304000
    while len(selected) < rows:
        row, team, flow = rp.exp.nav.random_route(index, split)
        cluster = int(team[-1])
        path = (row['task']['anatomy'], row['starts'][cluster], row['targets'][cluster])
        if path not in paths:
            paths.add(path)
            scene, _ = nav.scene_graph(json.dumps(row['task'], sort_keys=True))
            try:
                previous.route_particles(scene, row, cluster)
            except ValueError:
                index += 1
                continue
            selected.append(dict(index=index, scene_seed=row['task']['seed'],
                                 anatomy=path[0], start=path[1], target=path[2], flow=flow))
        index += 1
    return selected


def archived_ppo(folder, test):
    result = {c: [] for c in previous.COUNTS}
    for start in range(0, len(test), 72):
        subset = test[start:start + 72]
        batch = rp.exp.load(folder / f'test_{start:04}.json')
        for count in previous.COUNTS:
            result[count].extend(rp.prior.old.checked(batch[str(count)][:len(subset)], subset))
    return result


def compare_controls(pool, cases, out):
    result = {c: {} for c in previous.COUNTS}
    for arm in previous.ARMS:
        for start in range(0, len(cases), 96):
            subset = cases[start:start + 96]
            path = out / f'fresh_{arm}_{start:04}.json'
            if not path.exists():
                jobs = [(case, 'test', count, arm, out / 'old_avoidance_q.pt' if arm == 'rl' else None)
                        for case in subset for count in previous.COUNTS]
                rows = [row for row, _ in pool.map(previous.rollout, jobs, chunksize=1)]
                rp.exp.save(path, {c: rows[i::2] for i, c in enumerate(previous.COUNTS)})
            rows = rp.exp.load(path)
            for count in previous.COUNTS:
                result[count].setdefault(arm, []).extend(rp.prior.old.checked(rows[str(count)], subset))
            print(f'fresh {arm} {min(start + 96, len(cases))}/{len(cases)}', flush=True)
    return result


def compare_old_ppo(pool, cases, out, weights):
    result = {c: [] for c in previous.COUNTS}
    for start in range(0, len(cases), 96):
        subset = cases[start:start + 96]
        path = out / f'fresh_original_ppo_{start:04}.json'
        if not path.exists():
            jobs = [(case, 'test', count, 'eval', weights, 0, 0.)
                    for case in subset for count in previous.COUNTS]
            rows = [row for row, _ in pool.map(old.rollout, jobs, chunksize=1)]
            rp.exp.save(path, {c: rows[i::2] for i, c in enumerate(previous.COUNTS)})
        rows = rp.exp.load(path)
        for count in previous.COUNTS:
            result[count].extend(rp.prior.old.checked(rows[str(count)], subset))
        print(f'fresh original PPO {min(start + 96, len(cases))}/{len(cases)}', flush=True)
    return result


def report(out, tag, controls, original, refined):
    data = {}
    for count in previous.COUNTS:
        arms = dict(**controls[count], original_ppo=original[count], refined_ppo=refined[count])
        data[count] = {arm: previous.summary(arms['base'], rows) for arm, rows in arms.items()}
        for target in ('original_ppo', 'rule'):
            data[count][f'refined_vs_{target}'] = previous.summary(arms[target], refined[count])
        rp.exp.save(out / f'{tag}_{count}_paired.json',
                    {row['index']: {arm: records[i] for arm, records in arms.items()}
                     for i, row in enumerate(arms['base'])})
    rp.exp.save(out / f'{tag}_summary.json', data)
    print(tag, {count: {k: (v['safe'], v['n'], v['collision']) for k, v in arms.items()}
                for count, arms in data.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('--workers', type=int, default=18)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    panel = rp.exp.load(previous.PANEL)
    rng = np.random.default_rng(SEED)
    train_cases = [panel['train'][i] for i in rng.permutation(len(panel['train']))]
    old_validation_ids = set(rp.exp.load(args.original / 'protocol.json')['validation_indices'])
    validation = [row for row in panel['validation'] if row['index'] in old_validation_ids]
    order = {index: i for i, index in enumerate(rp.exp.load(args.original / 'protocol.json')['validation_indices'])}
    validation.sort(key=lambda row: order[row['index']])
    demo_count, round_size, rounds, fresh_n = (8, 8, 1, 4) if args.smoke else (320, 128, 4, 160)
    test = panel['test']
    if args.smoke:
        validation, test = validation[:4], test[:4]
    counts_by_round = ((8, 28, 28, 48), (28, 48), (28, 48), (28, 48, 48, 48))[:rounds]
    stages = [(train_cases[demo_count + i * round_size:demo_count + (i + 1) * round_size],
               counts, .115 - .012 * i) for i, counts in enumerate(counts_by_round)]
    fresh_path = out / 'fresh_routes.json'
    if not fresh_path.exists():
        blocked = {(row['anatomy'], row['start'], row['target']) for rows in panel.values() for row in rows}
        rp.exp.save(fresh_path, isolate(fresh_n, 'test', blocked))
    fresh = rp.exp.load(fresh_path)
    chosen = rp.exp.load(args.original / 'selection.json')
    original_weights = (args.original / f'policy_{chosen["chosen"]:02}.pt').resolve()
    if rp.cam.digest(original_weights) != chosen['sha256']:
        raise ValueError('Original PPO parameters changed')
    rp.cam.fix_json(out / 'protocol.json', dict(
        script=rp.cam.digest(__file__), simulator=rp.cam.digest(nav.__file__), panel=rp.cam.digest(previous.PANEL),
        original=chosen['sha256'], previous=rp.cam.digest(args.archive / 'protocol.json'),
        fresh=rp.cam.digest(fresh_path), variants=VARIANTS, seed=SEED, device=args.device,
        demo=[r['index'] for r in train_cases[:demo_count]], stages=[
            dict(routes=[r['index'] for r in rows], counts=counts, std=std) for rows, counts, std in stages],
        validation=[r['index'] for r in validation], test=len(test), fresh_n=len(fresh),
    ))
    avoid = out / 'old_avoidance_q.pt'
    if not avoid.exists():
        avoid.write_bytes((args.archive / 'avoidance_q.pt').read_bytes())
    variants = tuple(VARIANTS)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        train(pool, out, train_cases, demo_count, stages, args.device, variants)
        scores = {}
        for variant in variants:
            for round_n in (0, rounds):
                tag = f'validation_{variant}_{round_n:02}'
                weights = out / f'{variant}_{round_n:02}.pt'
                rows = evaluate(pool, validation, out, tag, variant, weights)
                scores[tag] = old.validation_score(rows)
                print(tag, scores[tag], flush=True)
        winner = max((v for v in variants), key=lambda v: scores[f'validation_{v}_{rounds:02}'])
        weights = out / f'{winner}_{rounds:02}.pt'
        rp.exp.save(out / 'selection.json', dict(winner=winner, round=rounds, scores=scores,
                                               sha256=rp.cam.digest(weights)))
        print(f'Frozen {winner} round {rounds}', flush=True)
        original = archived_ppo(args.original, test)
        matched = old.archived_controls(args.archive, args.baseline, panel['test'], test)
        repeat = evaluate(pool, test, out, 'repeat', winner, weights)
        report(out, 'repeat', matched, original, repeat)
        fresh_refined = evaluate(pool, fresh, out, 'fresh_refined', winner, weights)
        fresh_original = compare_old_ppo(pool, fresh, out, original_weights)
        fresh_controls = compare_controls(pool, fresh, out)
        report(out, 'fresh', fresh_controls, fresh_original, fresh_refined)


if __name__ == '__main__':
    main()
