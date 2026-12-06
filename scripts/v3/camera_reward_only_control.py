"""Matched-budget reward-only PPO control, starting from the unchanged optical prior."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_camera_residual as experiment

cam = experiment.cam
OUT = cam.OUT


def update(model, data, device):
    opt = torch.optim.Adam(model.parameters(), lr=8.e-5)
    indices = torch.arange(len(data['state']), device=device)
    with torch.no_grad():
        old_mean = torch.cat([model(data['image'][i], data['state'][i])[0] for i in indices.split(512)])
        old_logp = -.5 * ((data['action'] - old_mean) / cam.STD).square().sum(1)
        adv = data['advantage']
        adv = (adv - adv.mean()) / adv.std().clamp_min(1.e-6)
    for _ in range(3):
        for i in indices[torch.randperm(len(indices), device=device)].split(256):
            mean, value = model(data['image'][i], data['state'][i])
            logp = -.5 * ((data['action'][i] - mean) / cam.STD).square().sum(1)
            ratio = (logp - old_logp[i]).clamp(-8, 8).exp()
            gain = torch.minimum(ratio * adv[i], ratio.clamp(.85, 1.15) * adv[i])
            loss = -gain.mean() + .18 * F.smooth_l1_loss(value, data['returns'][i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .7)
            opt.step()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(experiment.SEED)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = cam.ActorCritic().to(device)
    path = OUT / 'reward_0.pt'
    if not path.exists():
        experiment.save_weights(model, path)
    design = dict(arm='Reward-only PPO from exact zero residual, using the same training episodes, exploration, reward and clipped PPO objective.',
                  rounds=experiment.ROUNDS, episodes_per_round=experiment.EPISODES,
                  selection='Final checkpoint fixed before evaluation; secondary diagnostic.',
                  cohort_hash=cam.digest(OUT/'cohorts.json'), source_hash=cam.digest(__file__))
    cam.fix_json(OUT/'reward_protocol.json', design)
    for it in range(1, experiment.ROUNDS + 1):
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        next_path = OUT / f'reward_{it}.pt'
        if not next_path.exists():
            start = 3170000 + (it - 1) * experiment.EPISODES
            jobs = [(j, 'train', 'explore', str(path), it) for j in range(start, start + experiment.EPISODES)]
            rows, data = cam.batch(jobs, 7)
            cam.prev.save(OUT / f'reward_train_{it}.json', rows)
            update(model, experiment.tensors(data, device), device)
            experiment.save_weights(model, next_path)
            print('reward-only', it, sum(r['ending']=='success' for r in rows), flush=True)
        path = next_path
    from concurrent.futures import ProcessPoolExecutor
    cohorts = cam.prev.load(OUT/'cohorts.json')
    with ProcessPoolExecutor(max_workers=8, initializer=cam.single_thread) as pool:
        for split, cohort in cohorts.items():
            experiment.eval_arm(pool, cohort, split, f'reward_{experiment.ROUNDS}')


if __name__ == '__main__':
    main()
