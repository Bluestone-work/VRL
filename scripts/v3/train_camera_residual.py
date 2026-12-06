"""Train image residuals by imitation and PPO, then freeze models for a paired confirmation."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_residual_policy as cam
from scripts.v3 import replicate_fork_visual_policy as panels

OUT = cam.OUT
WORKERS = 18
SEED = 5137
ROUNDS = 6
EPISODES = 128
LARGE = .10


def panel():
    path = OUT / 'cohorts.json'
    if path.exists():
        return cam.prev.load(path)
    excluded = panels.blocklists()
    for r in cam.prev.load(panels.OUT / 'cases.json'):
        for key, used in zip(panels.KEY, excluded):
            used.add(key(r))
    cohorts = {}
    with ProcessPoolExecutor(max_workers=12, initializer=cam.single_thread) as pool:
        for name, n, start in [('validation', 192, 3946000), ('confirmation', 768, 3988000)]:
            rows = []
            while len(rows) < n:
                for r in pool.map(cam.prev.route_info, range(start, start + 192), chunksize=4):
                    if any(key(r) in used for key, used in zip(panels.KEY, excluded)):
                        continue
                    rows.append(r)
                    for key, used in zip(panels.KEY, excluded):
                        used.add(key(r))
                    if len(rows) == n:
                        break
                start += 192
            cohorts[name] = rows
    cam.prev.save(path, cohorts)
    return cohorts


def save_weights(model, path):
    tmp = path.with_suffix('.tmp')
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def tensors(data, device):
    return {k: torch.from_numpy(v).to(device) for k, v in data.items()}


def read_demos(prefixes, device):
    files = [p for prefix in prefixes for p in sorted(OUT.glob(f'{prefix}_*.npz'))]
    expected = sum({'demo': 13, 'dagger': 4}[prefix] for prefix in prefixes)
    if len(files) != expected:
        raise ValueError(f'Expected {expected} completed demonstration batches, found {len(files)}')
    arrays = {k: [] for k in ('state', 'image', 'target')}
    for p in files:
        with np.load(p) as batch:
            for k in arrays:
                arrays[k].append(batch[k])
    data = {k: np.concatenate(v) for k, v in arrays.items()}
    return tensors(data, device)


def copying_loss(model, data, idx):
    pred = model(data['image'][idx], data['state'][idx])[0]
    return F.smooth_l1_loss(pred, data['target'][idx], beta=.15)


def imitate(model, data, epochs, device, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    batch_size = 384
    for _ in range(epochs):
        for idx in torch.randperm(len(data['state']), device=device).split(batch_size):
            loss = copying_loss(model, data, idx)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()


def policy_gradient(model, data, demos, device):
    opt = torch.optim.Adam(model.parameters(), lr=8.e-5)
    with torch.no_grad():
        old_means = torch.cat([model(data['image'][idx], data['state'][idx])[0]
                               for idx in torch.arange(len(data['state']), device=device).split(512)])
        old_logp = -.5 * ((data['action'] - old_means) / cam.STD).square().sum(1)
        advantage = data['advantage']
        advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1.e-6)
    for _ in range(3):
        for idx in torch.randperm(len(advantage), device=device).split(256):
            mean, v = model(data['image'][idx], data['state'][idx])
            logp = -.5 * ((data['action'][idx] - mean) / cam.STD).square().sum(1)
            ratio = (logp - old_logp[idx]).clamp(-8, 8).exp()
            surrogate = torch.minimum(ratio * advantage[idx], ratio.clamp(.85, 1.15) * advantage[idx])
            anchor = torch.randint(len(demos['state']), (128,), device=device)
            loss = (-surrogate.mean() + .18 * F.smooth_l1_loss(v, data['returns'][idx])
                    + .20 * copying_loss(model, demos, anchor))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .7)
            opt.step()


def train(device):
    model = cam.ActorCritic().to(device)
    demos = read_demos(['demo'], device)
    path = OUT / 'bc.pt'
    if not path.exists():
        imitate(model, demos, 18, device, .00065)
        save_weights(model, path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    cam.demonstration(3150000, 384, 'dagger', str(path), workers=WORKERS)
    all_demos = read_demos(['demo', 'dagger'], device)
    path = OUT / 'dagger.pt'
    if not path.exists():
        imitate(model, all_demos, 12, device, .00028)
        save_weights(model, path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    for iteration in range(1, ROUNDS + 1):
        serial = iteration
        next_path = OUT / f'ppo_{iteration}.pt'
        if not next_path.exists():
            start = 3170000 + (iteration - 1) * EPISODES
            rows, batch = cam.batch([(j, 'train', 'explore', str(path), serial)
                                     for j in range(start, start + EPISODES)], WORKERS)
            cam.prev.save(OUT / f'ppo_train_{iteration}.json', rows)
            policy_gradient(model, tensors(batch, device), all_demos, device)
            save_weights(model, next_path)
            print('PPO', iteration, sum(r['ending']=='success' for r in rows), '/', len(rows), flush=True)
        model.load_state_dict(torch.load(next_path, weights_only=True, map_location=device))
        path = next_path


def eval_arm(pool, cohort, name, arm):
    directory = OUT / name
    directory.mkdir(exist_ok=True)
    path = directory / f'{arm}.json'
    if not path.exists():
        baseline = arm in ('prior', 'fixed')
        weights = None if baseline else str(OUT / f'{arm}.pt')
        jobs = [(r['index'], 'test', arm if baseline else 'actor', weights, 0) for r in cohort]
        rows = [r for r, data in pool.map(cam.run_episode, jobs, chunksize=2)]
        cam.prev.save(path, rows)
    rows = cam.prev.load(path)
    if any(any(a[k] != b[k] for k in cam.prev.ID) for a,b in zip(cohort, rows, strict=True)):
        raise ValueError('Paired evaluation route mismatch')
    return rows


def assess(cohorts):
    candidates = ('bc', 'dagger', 'ppo_2', 'ppo_4', 'ppo_6')
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=cam.single_thread) as pool:
        def assess_arm(name, arm):
            return eval_arm(pool, cohorts[name], name, arm)
        prior = assess_arm('validation', 'prior')
        stats = {arm:cam.prev.metrics(prior, assess_arm('validation', arm)) for arm in candidates}
        primary = max(candidates[2:], key=lambda k:cam.prev.ranking(stats[k]))
        imitation = max(candidates[:2], key=lambda k:cam.prev.ranking(stats[k]))
        lock = dict(primary=primary, imitation=imitation, validation=stats,
                    hashes={k:cam.digest(OUT / (k+'.pt')) for k in (primary, imitation, 'dagger')},
                    cohorts=cam.digest(OUT/'cohorts.json'))
        cam.fix_json(OUT/'selection.json', lock)
        print('frozen', primary, imitation, stats, flush=True)
        for arm in dict.fromkeys(('fixed', 'prior', imitation, 'dagger', primary)):
            assess_arm('confirmation', arm)


def main():
    torch.set_num_threads(1)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(SEED)
    cohorts = panel()
    protocol = dict(primary='PPO residual versus the same controller with zero residual, starting from frozen 9041.',
                    large_absolute_gain=LARGE, paired_test='two-sided exact McNemar, alpha .05',
                    secondary=['PPO versus fixed rule', 'PPO versus its DAgger starting point', 'imitation versus zero residual'],
                    endpoint='First-contact-free arrival on 768 new route identities and scene seeds.',
                    observations='Local XY/XZ optical masks, sparse branch direction and range, velocity, commanded motion, validity, age, visible particles, baseline reference, filtered drift.',
                    training_only='Full-route centreline expert labels; PPO uses geodesic progress and success/failure reward.',
                    arms=['bc', 'dagger', 'ppo_2', 'ppo_4', 'ppo_6'], seed=SEED, training_start=3140000,
                    demonstration_episodes=1248, dagger_episodes=384, ppo_episodes=ROUNDS*EPISODES,
                    validation='Select PPO and imitation independently by rescues - 1.5 losses vs prior, then fewer losses and shorter scored time.',
                    max_reference='Same per-state bound as max(0.78 mm, baseline reference norm) applied to learned residual output; 1.50 mm/s actuator, five ticks.',
                    cohort_hash=cam.digest(OUT/'cohorts.json'), policy_hash=cam.digest(Path(cam.__file__)),
                    training_hash=cam.digest(Path(__file__)))
    cam.fix_json(OUT/'protocol.json', protocol)
    train(device)
    assess(cohorts)


if __name__ == '__main__':
    main()
