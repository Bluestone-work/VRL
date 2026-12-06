"""Safe multi-teacher distillation, interactive DAgger, and Critic pretraining for VisualDirectActorCritic."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.v3 import visual_direct_ppo as vdp


rp, study, previous, old = vdp.rp, vdp.study, vdp.previous, vdp.old
SYMMETRIES = list(vdp.CUBE_SYM_PERMS.keys())


def frame_risk(obs):
    raw = obs[:previous.FEATURE_COUNT]
    min_wall = float(raw[13:21].min())
    slots = raw[21:56].reshape(previous.SLOTS, 7)
    vis_dists = [float(np.linalg.norm(s[1:4])) for s in slots if s[0] > 0.0]
    min_part = min(vis_dists) if vis_dists else 2.0
    return float(min_wall < 0.30 or min_part < 0.60)


def collect_teacher_episode(job):
    case, count, teacher_kind, teacher_path = job
    row, team, flow = study.scenario(case, 'train', count)
    student_cam = vdp.VisualCameraState()
    if teacher_kind == 'refined':
        ctx = study.CameraContext()
        teacher = study.frozen(str(teacher_path), True)
        rule_ctrl = None
    else:
        ctx = None
        teacher = None
        rule_ctrl = previous.ResidualAvoidance('rule', None)

    images, states, labels, risks = [], [], [], []
    normal = np.array([0.0, 0.0, 1.0])

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        nonlocal normal
        if teacher_kind == 'refined':
            im_t, hist_t, guide, _, _ = ctx.observe(obs, masks, pos, goal)
            inputs = (torch.from_numpy(x[None]) for x in (im_t, hist_t, study.encode_offset(guide)))
            latent, _ = teacher(*inputs)
            move = study.decode_offset(latent[0]).numpy().astype(np.float32)
        else:
            cand, normal = study.references(goal - pos, normal, 12)
            move = rule_ctrl.transform(obs, cand, masks, pos, goal)[0].astype(np.float32)
        move = rp.cam.limited(move, vdp.MAX_OFFSET_MM * 0.96).astype(np.float32)
        img_u8, st_seq = student_cam.observe(obs, masks, pos, goal)
        student_cam.record_action(move)
        images.append(img_u8)
        states.append(st_seq)
        labels.append(move)
        risks.append(frame_risk(obs))
        return move

    result, _, _ = vdp.nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=previous.SPEED,
        reference_policy=policy,
    )
    ending = result['ending']
    meta = dict(
        index=case['index'], obstacles=count, teacher=teacher_kind,
        ending=ending, actions=len(labels),
    )
    if ending != 'success':
        return None, meta
    return dict(
        image=np.stack(images).astype(np.uint8),
        state=np.stack(states).astype(np.float32),
        action=np.stack(labels).astype(np.float32),
        risk=np.asarray(risks, dtype=np.float32),
    ), meta


def collect_dagger_episode(job):
    case, count, student_path, teacher_kind, teacher_path, seed = job
    row, team, flow = study.scenario(case, 'train', count)
    student_cam = vdp.VisualCameraState()
    student = vdp.frozen_model(str(student_path))
    if teacher_kind == 'refined':
        ctx = study.CameraContext()
        teacher = study.frozen(str(teacher_path), True)
        rule_ctrl = None
    else:
        ctx = None
        teacher = None
        rule_ctrl = previous.ResidualAvoidance('rule', None)
    rng = np.random.default_rng([seed, case['index'], count])

    images, states, labels, risks = [], [], [], []
    teacher_interventions = 0
    normal = np.array([0.0, 0.0, 1.0])

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        nonlocal teacher_interventions, normal
        if teacher_kind == 'refined':
            im_t, hist_t, guide, _, _ = ctx.observe(obs, masks, pos, goal)
            t_in = (torch.from_numpy(x[None]) for x in (im_t, hist_t, study.encode_offset(guide)))
            t_latent, _ = teacher(*t_in)
            raw_t_move = study.decode_offset(t_latent[0]).numpy()
        else:
            cand, normal = study.references(goal - pos, normal, 12)
            raw_t_move = rule_ctrl.transform(obs, cand, masks, pos, goal)[0]
        t_move = rp.cam.limited(raw_t_move, vdp.MAX_OFFSET_MM * 0.96).astype(np.float32)

        img_u8, st_seq = student_cam.observe(obs, masks, pos, goal)
        s_latent = student.act_mean(
            torch.from_numpy(img_u8[None]), torch.from_numpy(st_seq[None])
        )[0].numpy()
        s_move = vdp.decode_offset_np(s_latent)

        gap = float(np.linalg.norm(s_move - t_move))
        use_teacher = (rng.random() < 0.30) or (gap > 0.42)
        executed = t_move if use_teacher else s_move
        teacher_interventions += int(use_teacher)

        student_cam.record_action(executed)
        images.append(img_u8)
        states.append(st_seq)
        labels.append(t_move)
        risks.append(max(frame_risk(obs), float(gap > 0.22)))
        return executed

    result, _, _ = vdp.nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance='forks', active_speed_mm_s=previous.SPEED,
        reference_policy=policy,
    )
    ending = result['ending']
    meta = dict(
        index=case['index'], obstacles=count, teacher=teacher_kind, ending=ending,
        actions=len(labels), teacher_steps=teacher_interventions,
    )
    if ending != 'success':
        return None, meta
    return dict(
        image=np.stack(images).astype(np.uint8),
        state=np.stack(states).astype(np.float32),
        action=np.stack(labels).astype(np.float32),
        risk=np.asarray(risks, dtype=np.float32),
    ), meta


def train_actor_imitation(model, data, epochs, lr_start, lr_end, seed, device):
    img = torch.from_numpy(data['image']).to(device)
    st = torch.from_numpy(data['state']).to(device)
    act = torch.from_numpy(data['action']).to(device)
    risk = torch.from_numpy(data['risk']).to(device)
    n = len(act)

    gpu_rng = torch.Generator(device=device).manual_seed(seed)
    py_rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.actor_net.parameters(), lr=lr_start, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr_end)

    for epoch in range(1, epochs + 1):
        sq_sum = 0.0
        for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            sx, sy, sz, swap = SYMMETRIES[int(py_rng.integers(len(SYMMETRIES)))]
            img_m, st_m, act_m = vdp.mirror_batch(
                img[idx], st[idx], act[idx], sx=sx, sy=sy, sz=sz, swap=swap
            )
            mu = model.act_mean(img_m, st_m)
            pred = vdp.decode_offset(mu)
            err2 = (pred - act_m).square().sum(dim=1)
            weights = 1.0 + 2.5 * risk[idx]
            loss = (weights * err2).sum() / weights.sum() + 1.0e-4 * mu.square().sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor_net.parameters(), 1.0)
            opt.step()
            sq_sum += float(err2.detach().sum().item())
        sched.step()
        if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
            rmse = (sq_sum / n) ** 0.5
            print(f'Imitation epoch {epoch:02d}/{epochs}, RMSE {rmse:.4f} mm', flush=True)


def pretrain_critic(model, pool, train_cases, temp_weights, epochs, seed, device):
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(train_cases), size=min(320, len(train_cases)), replace=False)
    jobs = [
        ({k: train_cases[i][k] for k in rp.exp.ID}, 'train', previous.COUNTS[j % 2], seed, 0, temp_weights, True)
        for j, i in enumerate(chosen)
    ]
    results = list(pool.map(vdp.rollout, jobs, chunksize=1))
    records, batches = zip(*results)
    img = torch.from_numpy(np.concatenate([b['image'] for b in batches])).to(device)
    st = torch.from_numpy(np.concatenate([b['state'] for b in batches])).to(device)
    ret = torch.from_numpy(np.concatenate([b['returns'] for b in batches])).to(device)
    n = len(ret)

    gpu_rng = torch.Generator(device=device).manual_seed(seed + 1)
    py_rng = np.random.default_rng(seed + 1)
    opt = torch.optim.AdamW(model.critic_net.parameters(), lr=5.0e-4, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5.0e-5)

    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            sx, sy, sz, swap = SYMMETRIES[int(py_rng.integers(len(SYMMETRIES)))]
            img_m, st_m = vdp.mirror_batch(img[idx], st[idx], sx=sx, sy=sy, sz=sz, swap=swap)
            v = model.value(img_m, st_m)
            loss = F.smooth_l1_loss(v, ret[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.critic_net.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().item()) * len(idx)
        sched.step()
        if epoch in (1, 10, 20, epochs):
            print(f'Critic pretrain epoch {epoch:02d}/{epochs}, smooth_l1 {loss_sum / n:.4f}', flush=True)
    endings = dict(Counter(r['ending'] for r in records))
    print(f'Critic pretrain episodes={len(records)}, steps={n}, endings={endings}', flush=True)
    return dict(episodes=len(records), steps=n, endings=endings)


def concat_chunks(chunks):
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--fresh-panel', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=22)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=61250)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    panel = rp.exp.load(previous.PANEL)
    fresh = rp.exp.load(args.fresh_panel)
    vdp.base_direct.audit(panel, fresh)

    full_train = panel['train']
    perm_rng = np.random.default_rng(args.seed)
    demo_train = (
        full_train[:16]
        if args.smoke
        else [full_train[i] for i in perm_rng.permutation(len(full_train))[:640]]
    )
    old_ids = rp.exp.load(args.original / 'protocol.json')['validation_indices']
    val_map = {c['index']: c for c in panel['validation']}
    validation = [val_map[i] for i in old_ids[:4 if args.smoke else 96]]

    demo_npz = out / 'safe_demos.npz'
    bc_path = out / 'student_bc.pt'
    dagger_npz = out / 'safe_dagger.npz'
    dagger_path = out / 'student_dagger.pt'
    init_path = out / 'student_init.pt'

    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        if not demo_npz.exists():
            primary_jobs = [
                (case, count, 'refined', args.teacher)
                for case in demo_train for count in previous.COUNTS
            ]
            chunks, metas, failed_pairs = [], [], []
            for start in range(0, len(primary_jobs), 256):
                sub = primary_jobs[start:start + 256]
                for (case, count, _, _), (chunk, meta) in zip(
                    sub, pool.map(collect_teacher_episode, sub, chunksize=2)
                ):
                    metas.append(meta)
                    if chunk is not None:
                        chunks.append(chunk)
                    else:
                        failed_pairs.append((case, count))
                print(
                    f'Refined teacher progress: {min(start + 256, len(primary_jobs))}/{len(primary_jobs)}, '
                    f'safe={len(chunks)}',
                    flush=True,
                )
            fallback_jobs = [(case, count, 'rule', None) for case, count in failed_pairs]
            rule_rescued = 0
            for start in range(0, len(fallback_jobs), 256):
                sub = fallback_jobs[start:start + 256]
                for chunk, meta in pool.map(collect_teacher_episode, sub, chunksize=2):
                    metas.append(meta)
                    if chunk is not None:
                        chunks.append(chunk)
                        rule_rescued += 1
                print(
                    f'Rule fallback progress: {min(start + 256, len(fallback_jobs))}/{len(fallback_jobs)}, '
                    f'rescued={rule_rescued}',
                    flush=True,
                )
            demo_data = concat_chunks(chunks)
            with demo_npz.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **demo_data)
            demo_npz.with_suffix('.tmp').replace(demo_npz)
            rp.exp.save(out / 'demonstrations.json', dict(
                teacher=str(args.teacher),
                teacher_sha256=rp.cam.digest(args.teacher),
                total_pairs=len(primary_jobs),
                safe_episodes=len(chunks),
                rule_fallback_episodes=rule_rescued,
                actions=int(len(demo_data['action'])),
                max_mm=float(np.linalg.norm(demo_data['action'], axis=1).max()),
                risk_fraction=float(demo_data['risk'].mean()),
                safe_pairs=[
                    dict(index=m['index'], obstacles=m['obstacles'], teacher=m['teacher'])
                    for m in metas if m['ending'] == 'success'
                ],
            ))
            print(f'Saved safe_demos.npz: {len(chunks)} safe episodes, {len(demo_data["action"])} steps', flush=True)
        else:
            with np.load(demo_npz) as d:
                demo_data = {k: d[k] for k in ('image', 'state', 'action', 'risk')}
            print(f'Loaded cached safe_demos.npz: {len(demo_data["action"])} steps', flush=True)

        if not bc_path.exists():
            torch.manual_seed(args.seed)
            bc_model = vdp.VisualDirectActorCritic().to(device)
            train_actor_imitation(
                bc_model, demo_data, epochs=4 if args.smoke else 48,
                lr_start=1.0e-3, lr_end=5.0e-5, seed=args.seed, device=device,
            )
            vdp.save_weights(bc_model, bc_path)

        bc_val = vdp.evaluate(pool, validation, out, args.seed, bc_path, 'validation_bc')
        bc_s96 = old.validation_score(bc_val)
        bc_s48 = vdp.subset_validation_score(bc_val, min(48, len(validation)))
        print('Student BC validation: val96=', bc_s96, 'val48=', bc_s48, flush=True)

        if not dagger_npz.exists():
            rng = np.random.default_rng(args.seed + 10)
            case_by_id = {c['index']: c for c in demo_train}
            safe_pairs = rp.exp.load(out / 'demonstrations.json')['safe_pairs']
            n_dag_pairs = min(len(safe_pairs), 16 if args.smoke else 640)
            chosen_idx = rng.choice(len(safe_pairs), size=n_dag_pairs, replace=False)
            dag_jobs = [
                (
                    case_by_id[safe_pairs[i]['index']],
                    safe_pairs[i]['obstacles'],
                    bc_path,
                    safe_pairs[i]['teacher'],
                    args.teacher,
                    args.seed + 10,
                )
                for i in chosen_idx
            ]
            dag_chunks, dag_metas = [], []
            for start in range(0, len(dag_jobs), 256):
                sub = dag_jobs[start:start + 256]
                for chunk, meta in pool.map(collect_dagger_episode, sub, chunksize=2):
                    dag_metas.append(meta)
                    if chunk is not None:
                        dag_chunks.append(chunk)
                print(
                    f'DAgger progress: {min(start + 256, len(dag_jobs))}/{len(dag_jobs)}, '
                    f'safe={len(dag_chunks)}',
                    flush=True,
                )
            dag_data = concat_chunks(dag_chunks) if dag_chunks else {
                k: demo_data[k][:0] for k in demo_data
            }
            with dagger_npz.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **dag_data)
            dagger_npz.with_suffix('.tmp').replace(dagger_npz)
            rp.exp.save(out / 'dagger_summary.json', dict(
                attempted_episodes=len(dag_jobs),
                safe_episodes=len(dag_chunks),
                actions=int(len(dag_data['action'])),
                endings=dict(Counter(m['ending'] for m in dag_metas)),
            ))
            print(
                f'Saved safe_dagger.npz: {len(dag_chunks)}/{len(dag_jobs)} safe episodes, '
                f'{len(dag_data["action"])} steps',
                flush=True,
            )
        else:
            with np.load(dagger_npz) as d:
                dag_data = {k: d[k] for k in ('image', 'state', 'action', 'risk')}
            print(f'Loaded cached safe_dagger.npz: {len(dag_data["action"])} steps', flush=True)

        if not dagger_path.exists():
            combined = concat_chunks([demo_data, dag_data])
            torch.manual_seed(args.seed + 20)
            dag_model = vdp.VisualDirectActorCritic().to(device)
            dag_model.load_state_dict(torch.load(bc_path, map_location=device, weights_only=True))
            train_actor_imitation(
                dag_model, combined, epochs=4 if args.smoke else 28,
                lr_start=4.0e-4, lr_end=3.0e-5, seed=args.seed + 20, device=device,
            )
            vdp.save_weights(dag_model, dagger_path)

        dag_val = vdp.evaluate(pool, validation, out, args.seed, dagger_path, 'validation_dagger')
        dag_s96 = old.validation_score(dag_val)
        dag_s48 = vdp.subset_validation_score(dag_val, min(48, len(validation)))
        print('Student DAgger validation: val96=', dag_s96, 'val48=', dag_s48, flush=True)

        use_dagger = tuple(dag_s96) >= tuple(bc_s96)
        chosen_actor_path = dagger_path if use_dagger else bc_path
        chosen_name = 'student_dagger.pt' if use_dagger else 'student_bc.pt'

        if not init_path.exists():
            torch.manual_seed(args.seed + 30)
            init_model = vdp.VisualDirectActorCritic(init_log_std=-2.35).to(device)
            init_model.load_state_dict(torch.load(chosen_actor_path, map_location=device, weights_only=True))
            with torch.no_grad():
                init_model.log_std.fill_(-2.35)
            temp_ckpt = out / 'critic_rollout_actor.pt'
            vdp.save_weights(init_model, temp_ckpt)
            critic_stats = pretrain_critic(
                init_model, pool, full_train[:16] if args.smoke else full_train, temp_ckpt,
                epochs=4 if args.smoke else 28, seed=args.seed + 30, device=device,
            )
            temp_ckpt.unlink()
            vdp.save_weights(init_model, init_path)
            rp.exp.save(out / 'distill_selection.json', dict(
                chosen_actor=chosen_name,
                bc_val96=bc_s96, bc_val48=bc_s48,
                dagger_val96=dag_s96, dagger_val48=dag_s48,
                critic_pretrain=critic_stats,
                student_init_sha256=rp.cam.digest(init_path),
            ))
            print('Saved student_init.pt from', chosen_name, flush=True)


if __name__ == '__main__':
    main()
