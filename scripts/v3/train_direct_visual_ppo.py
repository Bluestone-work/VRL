"""Full-episode, camera-only PPO with a direct continuous displacement action."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from marl.v3.direct_waypoint_q import _PIXELS, _RAYS
from marl.v3.waypoint_dqn import clearance_costs
from scripts.v3 import refine_continuous_obstacle_avoidance as study


rp, nav, old, previous = study.rp, study.nav, study.old, study.previous
MODES = ('world', 'goal_frame', 'dense_safety')
PERIOD = previous.PERIOD
LIMIT_MM = .85
HISTORY = 3
WIDTH = previous.FEATURE_COUNT + 1 + 4 + 24 + 1
AXES = np.eye(3, dtype=np.float32)
RAY_IDS = np.r_[0:6, 6:166:9]


def action_offset(latent, basis, limit=LIMIT_MM):
    return (limit * latent / np.sqrt(1. + latent @ latent)) @ basis


def action_basis(direction, normal):
    length = np.linalg.norm(direction)
    axis = direction / length if length > 1.e-6 else AXES[0]
    lateral = normal - axis * (normal @ axis)
    if np.linalg.norm(lateral) < .15:
        perpendicular = AXES[np.argmin(np.abs(axis))]
        lateral = perpendicular - axis * (axis @ perpendicular)
    lateral /= np.linalg.norm(lateral)
    return np.stack((axis, lateral, np.cross(axis, lateral)))


class CameraState:
    def __init__(self, mode):
        self.mode = mode
        self.frames = deque(maxlen=HISTORY)
        self.drift = np.zeros(3, np.float32)
        self.normal = AXES[2].copy()
        self.goal = None

    def observe(self, obs, masks, goal):
        raw = obs[:previous.FEATURE_COUNT]
        valid = raw[9:12].all()
        if valid:
            estimate = np.clip(raw[3:6] - previous.SPEED * raw[6:9], -1., 1.)
            self.drift = .72 * self.drift + .28 * estimate
        else:
            self.drift *= .93
        distance = np.linalg.norm(raw[:3])
        basis = AXES
        if self.mode != 'world':
            basis = action_basis(raw[:3], self.normal)
            self.normal = basis[1]
        state = raw.copy()
        state[:3] = basis @ (raw[:3] / max(distance, 1.e-6))
        for start in (3, 6):
            state[start:start + 3] = basis @ raw[start:start + 3]
        slots = state[21:].reshape(previous.SLOTS, 7)
        slots[:, 1:4] = slots[:, 1:4] @ basis.T
        slots[:, 4:7] = slots[:, 4:7] @ basis.T
        # Biplane visibility along fixed rays is an observation, never an action menu.
        covered = masks.reshape(2, -1)[np.arange(2)[:, None, None, None], _PIXELS[:, RAY_IDS]]
        open_ray = (covered.sum(axis=-1) >= 2).all(axis=0)
        reach = np.logical_and.accumulate(open_ray, axis=1).mean(axis=1)
        new_goal = self.goal is None or not np.array_equal(self.goal, goal)
        self.goal = goal.copy()
        state = np.r_[state.clip(-3., 3.), np.log1p(distance) / 3.,
                      basis @ self.drift, float(valid), reach, float(new_goal)].astype(np.float32)
        aligned = self.mode == 'imitation'
        if aligned:
            state = np.concatenate((state, (_RAYS[RAY_IDS] @ basis.T).ravel().astype(np.float32)))
        if state.shape != (WIDTH + (3 * len(RAY_IDS) if aligned else 0),):
            raise ValueError(f'Unexpected observation width {state.shape}')
        self.frames.append(state)
        frames = [self.frames[0]] * (HISTORY - len(self.frames)) + list(self.frames)
        return np.concatenate(frames), basis


class ActorCritic(nn.Module):
    def __init__(self, aligned=False):
        super().__init__()
        width = WIDTH + (3 * len(RAY_IDS) if aligned else 0)
        self.actor = self.network(3, .025, width)
        self.critic = self.network(1, 1., width)
        self.log_std = nn.Parameter(torch.full((3,), -.95))

    @staticmethod
    def network(outputs, gain, width):
        net = nn.Sequential(nn.Linear(HISTORY * width, 128), nn.Tanh(),
                            nn.Linear(128, 96), nn.Tanh(), nn.Linear(96, outputs))
        for layer in (net[0], net[2], net[4]):
            nn.init.orthogonal_(layer.weight, gain if layer is net[4] else np.sqrt(2.))
            nn.init.zeros_(layer.bias)
        return net

    def forward(self, states):
        return self.actor(states), self.critic(states).squeeze(-1)

    def std(self):
        return self.log_std.clamp(-2.6, -.65).exp()


@lru_cache(maxsize=2)
def frozen(path, aligned=False):
    model = ActorCritic(aligned)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def rollout(job):
    case, split, count, mode, seed, serial, path, stochastic = job
    row, team, flow = study.scenario(case, split, count)
    cluster = int(team[-1])
    aligned = mode == 'imitation'
    actor = frozen(path, aligned)
    noise = actor.std().detach().numpy()
    rng = np.random.default_rng([seed, serial, case['index'], count])
    camera = CameraState(mode)
    states, actions, values, marks, logprobs = [], [], [], [], []
    initial = float(row['length_mm'][cluster])
    elapsed, remaining, exposure = 0., initial, 0.
    decisions = 0
    safety = mode in ('dense_safety', 'imitation')

    @torch.inference_mode()
    def policy(obs, masks, _pos, goal):
        nonlocal decisions
        state, basis = camera.observe(obs, masks, goal)
        mean, value = actor(torch.from_numpy(state))
        latent = mean.numpy()
        if stochastic:
            jitter = rng.standard_normal(3).astype(np.float32)
            latent = latent + noise * jitter
            states.append(state)
            actions.append(latent)
            values.append(value.item())
            logprobs.append(float(-.5 * (jitter @ jitter) - np.log(noise).sum()))
            marks.append((elapsed, remaining, exposure))
        decisions += 1
        return action_offset(latent, basis, study.MAX_OFFSET_MM if aligned else LIMIT_MM)

    def physics(env, info, distances, _velocity):
        nonlocal elapsed, remaining, exposure
        elapsed, remaining = float(env.elapsed_s), float(distances[cluster])
        if stochastic:
            _, radius, radial, _ = env.transport.coordinates(
                env.positions_mm[:2], env.edges[:2], env.solution)
            wall, particle = clearance_costs(env, 2, radius - radial - env.body_radius[:2])[:, cluster]
            wall_weight, obstacle_weight = (.85, 1.35) if safety else (.45, .8)
            exposure += info['step_duration_s'] * (wall_weight * wall + obstacle_weight * particle)

    result, _, _ = nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=previous.SPEED,
        reference_policy=policy, on_physics=physics,
    )
    ending = result['ending']
    if ending not in old.END_REWARD or decisions != sum(result['action_counts'][cluster]):
        raise ValueError(f'Unexpected termination or missing policy decisions: {case["index"]}')
    record = dict(**case, obstacles=count, ending=ending, actual_s=result['elapsed_s'],
                  time_s=result['time_s'], wall_s=result['wall_s'], particle_s=result['particle_s'],
                  particle_events=result['particle_events'], decisions=decisions, initial_route_mm=initial)
    if not stochastic:
        return record, None
    measured = np.asarray(marks + [(elapsed, remaining, exposure)])
    duration, _, cost = np.diff(measured, axis=0).T
    # A bounded, telescoping progress potential caps the undiscounted navigation
    # credit at +4 even after a long episode or a detour.
    potential = 4. * np.clip(1. - measured[:, 1] / max(initial, 1.), -1., 1.)
    reward = np.diff(potential) - .045 * duration - cost
    terminal = {'success': 7., 'collision': -8. if safety else -6., 'timeout': -4., 'lost': -7.}
    reward[-1] += terminal[ending]
    estimates = np.asarray(values, dtype=np.float32)
    advantage = old.advantages(reward, estimates, duration)
    record['reward'] = float(reward.sum())
    return record, {
        'state': np.asarray(states), 'action': np.asarray(actions),
        'logp': np.asarray(logprobs, dtype=np.float32),
        'advantage': advantage, 'returns': advantage + estimates,
    }


def fit(actor, optimizer, data, gpu_rng, device):
    keys = data[0].keys()
    d = {key: torch.as_tensor(np.concatenate([row[key] for row in data]), device=device,
                              dtype=torch.float32) for key in keys}
    n = len(d['action'])
    adv = d['advantage']
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1.e-6)
    epochs, losses = 0, []
    for epoch in range(4):
        for i in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            mu, value = actor(d['state'][i])
            std = actor.std()
            logp = -.5 * ((d['action'][i] - mu) / std).square().sum(1) - std.log().sum()
            ratio = (logp - d['logp'][i]).clamp(-10., 10.).exp()
            score = torch.minimum(ratio * adv[i], ratio.clamp(.85, 1.15) * adv[i])
            kl = ((ratio - 1.) - ratio.log()).mean()
            if kl.detach().item() > .035:
                return epochs, float(np.mean(losses)) if losses else 0.
            loss = -score.mean() + .45 * F.smooth_l1_loss(value, d['returns'][i]) - .006 * std.log().sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), .65)
            optimizer.step()
            losses.append(loss.detach().item())
        epochs = epoch + 1
    return epochs, float(np.mean(losses))


def save_weights(actor, path):
    torch.save(actor.state_dict(), path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def evaluate(pool, cases, args, path, stage):
    jobs = [(case, 'test', count, args.mode, args.seed, 0, path, False)
            for case in cases for count in previous.COUNTS]
    rows = [record for record, _ in pool.map(rollout, jobs, chunksize=1)]
    groups = {count: rows[i::2] for i, count in enumerate(previous.COUNTS)}
    for records in groups.values():
        rp.prior.old.checked(records, cases)
    rp.exp.save(args.out / f'{stage}_routes.json', groups)
    return groups


def train_cases(pool, panel, out):
    path = out / 'train_panel.json'
    if path.exists():
        return rp.exp.load(path)
    cases = panel['train']
    with_lengths = list(pool.map(route_length, cases, chunksize=8))
    ranked = sorted(with_lengths, key=lambda row: row['length_mm'])
    rp.exp.save(path, ranked)
    return ranked


def route_length(case):
    row, team, _ = rp.exp.nav.random_route(case['index'], 'train')
    return dict(**case, length_mm=row['length_mm'][int(team[-1])])


def plan(rng, ranked, steps, target, mode, count):
    fraction = steps / target
    if fraction < .08:
        choices, counts = ranked[:max(count, len(ranked) // 3)], (8, 8, 28)
    elif fraction < .24:
        choices, counts = ranked[:max(count, 2 * len(ranked) // 3)], (8, 28, 28, 48)
    else:
        choices = ranked
        counts = (28, 48, 48, 48) if mode == 'dense_safety' else (28, 48)
    indices = rng.choice(len(choices), size=count, replace=False)
    return [({k: choices[i][k] for k in rp.exp.ID}, counts[j % len(counts)]) for j, i in enumerate(indices)]


def audit(panel, fresh):
    groups = (panel['train'], panel['validation'], panel['test'], fresh)
    for key in (lambda x: x['index'], lambda x: x['scene_seed'],
                lambda x: (x['anatomy'], x['start'], x['target'])):
        seen = set()
        for group in groups:
            values = {key(x) for x in group}
            if len(values) != len(group) or values & seen:
                raise ValueError('Route overlap between training and evaluation')
            seen.update(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('mode', choices=(*MODES, 'imitation'))
    parser.add_argument('--initial-weights', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--routes-per-update', type=int, default=112)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--report-every', type=int, default=150_000)
    parser.add_argument('--fresh-panel', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    imitation = args.mode == 'imitation'
    if imitation != (args.initial_weights is not None):
        parser.error('Imitation mode requires the distilled student weights')
    if not args.smoke and not imitation and args.steps < 1_000_000:
        parser.error('Production training needs at least one million policy decisions')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    torch.manual_seed(args.seed)
    panel = rp.exp.load(previous.PANEL)
    fresh = rp.exp.load(args.fresh_panel)
    audit(panel, fresh)
    old_ids = rp.exp.load(args.original / 'protocol.json')['validation_indices']
    val = {c['index']: c for c in panel['validation']}
    validation = [val[i] for i in old_ids[:4 if args.smoke else 48]]
    test = panel['test'][:4] if args.smoke else panel['test']
    if args.smoke:
        fresh = fresh[:4]
    rp.cam.fix_json(args.out / 'protocol.json', dict(
        learner='on-policy PPO, complete single-cluster camera episodes', mode=args.mode, seed=args.seed,
        requested_decisions=args.steps, period_s=PERIOD, max_offset_mm=study.MAX_OFFSET_MM if imitation else LIMIT_MM,
        actor_input='camera, command-aligned estimated flow, wall rays, moving particles, local annotated goal',
        policy_action='three continuous coordinates, no guide/ref displacement/candidate selector',
        validation=[r['index'] for r in validation], test=len(test), fresh=len(fresh),
        source=rp.cam.digest(__file__), simulator=rp.cam.digest(nav.__file__),
        panel=rp.cam.digest(previous.PANEL), fresh_panel=rp.cam.digest(args.fresh_panel),
        device=args.device, routes_per_update=args.routes_per_update,
        **(dict(initial_weights=rp.cam.digest(args.initial_weights), aligned_ray_directions=True,
                learning_rate=.00008, validation_interval=args.report_every,
                selection='best validation including BC; safe arrivals, collisions, scored time',
                scenario_mix='all lengths; equal 28/48') if imitation else {}),
    ))
    state_path = args.out / 'training_state.pt'
    decimals = np.random.default_rng(args.seed)
    start_clock = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        ranked = panel['train'] if imitation else train_cases(pool, panel, args.out)
        actor = ActorCritic(imitation).to(args.device)
        if imitation:
            actor.load_state_dict(torch.load(args.initial_weights, map_location=args.device, weights_only=True))
        opt = torch.optim.AdamW(actor.parameters(), lr=8.e-5 if imitation else 2.5e-4, eps=1.e-5)
        gpu_rng = torch.Generator(device=args.device).manual_seed(args.seed)
        total, serial, last_val, best = 0, 0, 0, None
        latest = args.out / 'latest.pt'
        if state_path.exists():
            saved = torch.load(state_path, weights_only=False, map_location=args.device)
            actor.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            gpu_rng.set_state(saved['gpu_rng'].cpu())
            decimals.bit_generator.state = saved['routes_rng']
            total, serial, last_val, best = (saved[k] for k in ('total', 'serial', 'last_val', 'best'))
        if imitation and not state_path.exists():
            bc_path = args.out / 'checkpoint_0000000.pt'
            save_weights(actor, bc_path)
            groups = evaluate(pool, validation, args, bc_path, 'validation_0000000')
            best = dict(decisions=0, score=old.validation_score(groups), file=bc_path.name)
            rp.exp.save(args.out / 'selection.json', best)
            print('BC validation', best, flush=True)
        save_weights(actor, latest)
        started_at = total
        while total < args.steps:
            serial += 1
            if imitation:
                indices = decimals.choice(len(ranked), size=args.routes_per_update, replace=False)
                scheduled = [({k: ranked[i][k] for k in rp.exp.ID}, previous.COUNTS[j % 2])
                             for j, i in enumerate(indices)]
            else:
                scheduled = plan(decimals, ranked, total, args.steps, args.mode, args.routes_per_update)
            # Unique paths prevent workers from caching a previous version of the actor.
            weights = args.out / f'rollout_{serial:05}.pt'
            save_weights(actor, weights)
            jobs = [(case, 'train', count, args.mode, args.seed, serial, weights, True)
                    for case, count in scheduled]
            results = list(pool.map(rollout, jobs, chunksize=1))
            weights.unlink()
            records, data = zip(*results)
            delta = sum(row['decisions'] for row in records)
            if delta != sum(len(batch['action']) for batch in data):
                raise ValueError('Episode decision counter mismatch')
            epochs, loss = fit(actor, opt, data, gpu_rng, args.device)
            total += delta
            save_weights(actor, latest)
            histogram = dict(Counter(row['ending'] for row in records))
            rate = (total - started_at) / max(time.monotonic() - start_clock, .001)
            log = dict(update=serial, decisions=total, new_decisions=delta, episodes=len(records),
                       throughput=round(rate, 2), endings=histogram, loss=loss, epochs=epochs,
                       mean_reward=float(np.mean([r['reward'] for r in records])))
            with (args.out / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(log) + '\n')
            rp.exp.save(args.out / 'progress.json', log)
            print(log, flush=True)
            due = (total // args.report_every > last_val // args.report_every if imitation
                   else total - last_val >= args.report_every)
            if total >= args.steps or due:
                validation_weights = args.out / f'checkpoint_{total:07}.pt'
                save_weights(actor, validation_weights)
                groups = evaluate(pool, validation, args, validation_weights, f'validation_{total:07}')
                score = old.validation_score(groups)
                if imitation:
                    baseline = rp.exp.load(args.out / 'validation_0000000_routes.json')
                    comparison = {}
                    for count, rows in groups.items():
                        before = baseline[str(count)]
                        rp.prior.old.checked(rows, before)
                        paired = previous.summary(before, rows)
                        long = [r for r in rows if r['initial_route_mm'] >= 70.]
                        comparison[count] = dict(safe=paired['safe'], rescues=paired['rescues'],
                            losses=paired['losses'], long_routes=len(long),
                            long_wall_only=sum(r['ending'] == 'collision' and r['wall_s'] > 0
                                              and not r['particle_events'] and r['particle_s'] == 0
                                              for r in long))
                    rp.exp.save(args.out / f'paired_BC_{total:07}.json', comparison)
                last_val = total
                if best is None or score > tuple(best['score']):
                    best = dict(decisions=total, score=score, file=validation_weights.name)
                    rp.exp.save(args.out / 'selection.json', best)
                print('Validation', total, score, flush=True)
            torch.save(dict(model=actor.state_dict(), optimizer=opt.state_dict(),
                            routes_rng=decimals.bit_generator.state, gpu_rng=gpu_rng.get_state(),
                            total=total, serial=serial, last_val=last_val, best=best),
                       state_path.with_suffix('.tmp'))
            state_path.with_suffix('.tmp').replace(state_path)

        tested_at = best['decisions'] if imitation else total
        weights = args.out / f'checkpoint_{tested_at:07}.pt'
        tested = dict(decisions=tested_at, file=weights.name, sha256=rp.cam.digest(weights))
        results = evaluate(pool, test, args, weights, 'test')
        controls = old.archived_controls(args.archive, args.baseline, panel['test'], test)
        original = study.archived_ppo(args.original, test)
        study.report(args.out, 'test', controls, original, results)
        groups = evaluate(pool, fresh, args, weights, 'fresh')
        rp.exp.save(args.out / 'fresh_summary.json',
                    {c: previous.summary(rows, rows) for c, rows in groups.items()})
    rp.exp.save(args.out / 'complete.json', dict(decisions=total, tested=tested, best_validation=best,
                                                test_routes=len(test), fresh_routes=len(fresh)))


if __name__ == '__main__':
    main()
