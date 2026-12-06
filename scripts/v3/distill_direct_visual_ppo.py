"""Distill the frozen residual teacher's executed reference on training routes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.v3 import train_direct_visual_ppo as direct

study = direct.study


def demonstrate(job):
    case, count, teacher_path = job
    row, team, flow = study.scenario(case, 'train', count)
    student = direct.CameraState('imitation')
    context = study.CameraContext()
    teacher = study.frozen(teacher_path, True)
    states, labels = [], []

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        image, history, guide, _, _ = context.observe(obs, masks, pos, goal)
        inputs = (torch.from_numpy(x[None]) for x in (image, history, study.encode_offset(guide)))
        latent, _ = teacher(*inputs)
        move = study.decode_offset(latent[0]).numpy()
        state, basis = student.observe(obs, masks, goal)
        states.append(state)
        labels.append(basis @ move)
        return move

    result, _, _ = direct.nav.episode(
        row, flow, team, 'rule', 12, None, direct.rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=direct.previous.SPEED,
        reference_policy=policy)
    return np.stack(states), np.stack(labels), dict(index=case['index'], obstacles=count,
                                                   ending=result['ending'], actions=len(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('teacher', type=Path)
    parser.add_argument('--workers', type=int, default=18)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    direct.rp.cam.single_thread()
    rng = np.random.default_rng(61250)
    panel = direct.rp.exp.load(direct.previous.PANEL)
    cases = panel['train']
    jobs = [(case, count, args.teacher) for case in cases for count in (28, 48)]
    states, actions, routes = [], [], []
    total = 0
    with ProcessPoolExecutor(args.workers, initializer=direct.rp.cam.single_thread) as pool:
        # Finish each sampled episode. Randomize over both densities and all training routes.
        order = rng.permutation(len(jobs))
        for start in range(0, len(order), 48):
            batch = [jobs[i] for i in order[start:start+48]]
            for state, action, route in pool.map(demonstrate, batch):
                states.append(state)
                actions.append(action)
                routes.append(route)
                total += len(action)
            print(f'Teacher actions {total}, episodes {len(routes)}', flush=True)
            if total >= 50_000:
                break
    if total < 50_000:
        raise ValueError('Training panel exhausted before 50000 labels')
    x, y = np.concatenate(states), np.concatenate(actions)
    norm = np.linalg.norm(y, axis=1)
    if norm.max() > study.MAX_OFFSET_MM + 1.e-5 or not np.isfinite(x).all():
        raise ValueError('Invalid demonstration')
    np.savez(args.out/'teacher_samples.npz', state=x, action=y)
    direct.rp.exp.save(args.out/'demonstrations.json', dict(
        teacher=str(args.teacher), sha256=direct.rp.cam.digest(args.teacher), actions=total,
        max_mm=float(norm.max()), over_085=int((norm > .85).sum()), routes=routes))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(61250)
    model = direct.ActorCritic(True).to(device)
    x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    opt = torch.optim.AdamW(model.actor.parameters(), lr=.0008)
    for epoch in range(45):
        loss_sum = 0.
        for idx in torch.randperm(total, device=device).split(512):
            latent = model.actor(x[idx])
            pred = study.decode_offset(latent)
            loss = (pred - y[idx]).square().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item()*len(idx)
        if (epoch+1) % 5 == 0:
            print(f'BC epoch {epoch+1}, train displacement RMSE {(loss_sum/total)**.5:.4f} mm', flush=True)
    with torch.no_grad():
        model.log_std.fill_(-2.)
    direct.save_weights(model, args.out/'student_bc.pt')


if __name__ == '__main__':
    main()
