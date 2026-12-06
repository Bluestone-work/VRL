"""Safe multi-profile distillation, interactive DAgger, and Critic pretraining on the axial benchmark."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.v3 import axial_avoidance_benchmark as aab
from scripts.v3 import distill_visual_direct_ppo as base_distill
from scripts.v3 import visual_direct_ppo as vdp


rp, study, previous, old = vdp.rp, vdp.study, vdp.previous, vdp.old
SYMMETRIES = list(vdp.CUBE_SYM_PERMS.keys())


def axial_frame_risk(obs):
    raw = obs[:previous.FEATURE_COUNT]
    min_wall = float(raw[13:21].min())
    slots = raw[21:56].reshape(previous.SLOTS, 7)
    vis_dists = [float(np.linalg.norm(s[1:4])) for s in slots if s[0] > 0.0]
    min_part = min(vis_dists) if vis_dists else 2.0
    return float(min_wall < 0.32 or min_part < 0.72)


def _make_teacher(guidance, profile_idx, prior_cnn_ckpt):
    kw = aab.TEACHER_PROFILES[profile_idx]
    if guidance == 'pursuit':
        avoid = aab.CalibratedTrajectoryAvoidance(None, **kw)
        return avoid, None

    if profile_idx % 2 == 0 or prior_cnn_ckpt is None:
        base_ctrl = rp.CameraController(lambda _: 1)
        normal_ref = [np.array([0.0, 0.0, 1.0])]

        def base_nom(obs, masks, pos, goal):
            cands, normal_ref[0] = study.references(goal - pos, normal_ref[0], 12)
            return base_ctrl.transform(obs, cands, masks, pos, goal)[0]

        avoid = aab.CalibratedTrajectoryAvoidance(base_nom, **kw)
        return avoid, None

    prior_model = vdp.frozen_model(str(prior_cnn_ckpt))
    prior_cam = vdp.VisualCameraState()

    @torch.inference_mode()
    def cnn_nom(obs, masks, pos, goal):
        img_u8, st_seq = prior_cam.observe(obs, masks, pos, goal)
        lat = prior_model.act_mean(torch.from_numpy(img_u8[None]), torch.from_numpy(st_seq[None]))[0].numpy()
        return vdp.decode_offset_np(lat)

    avoid = aab.CalibratedTrajectoryAvoidance(cnn_nom, **kw)
    return avoid, prior_cam


def collect_axial_teacher_episode(job):
    case, count, guidance, profile_idx, prior_cnn_ckpt = job
    aab.activate_axial_benchmark()
    row, team, flow = aab.axial_scenario(case, 'train', count)
    student_cam = aab.AxialVisualCameraState()
    teacher_ctrl, prior_cam = _make_teacher(guidance, profile_idx, prior_cnn_ckpt)

    images, states, labels, risks = [], [], [], []

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        raw_move = teacher_ctrl(obs, masks, pos, goal)
        move = rp.cam.limited(raw_move, vdp.MAX_OFFSET_MM * 0.96).astype(np.float32)
        if prior_cam is not None:
            prior_cam.record_action(move)
        img_u8, st_seq = student_cam.observe(obs, masks, pos, goal)
        student_cam.record_action(move)
        images.append(img_u8)
        states.append(st_seq)
        labels.append(move)
        risks.append(axial_frame_risk(obs))
        return move

    result, _, _ = aab.nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance=guidance, active_speed_mm_s=previous.SPEED,
        reference_policy=policy,
    )
    ending = result['ending']
    meta = dict(
        index=case['index'],
        obstacles=count,
        profile=profile_idx,
        ending=ending,
        actions=len(labels),
    )
    if ending != 'success':
        return None, meta
    return dict(
        image=np.stack(images).astype(np.uint8),
        state=np.stack(states).astype(np.float32),
        action=np.stack(labels).astype(np.float32),
        risk=np.asarray(risks, dtype=np.float32),
    ), meta


def collect_axial_dagger_episode(job):
    case, count, guidance, student_path, profile_idx, prior_cnn_ckpt, seed = job
    aab.activate_axial_benchmark()
    row, team, flow = aab.axial_scenario(case, 'train', count)
    student_cam = aab.AxialVisualCameraState()
    student = aab.frozen_axial_model(str(student_path))
    teacher_ctrl, prior_cam = _make_teacher(guidance, profile_idx, prior_cnn_ckpt)
    rng = np.random.default_rng([seed, case['index'], count])

    images, states, labels, risks = [], [], [], []
    interventions = 0

    @torch.inference_mode()
    def policy(obs, masks, pos, goal):
        nonlocal interventions
        raw_t = teacher_ctrl(obs, masks, pos, goal)
        t_move = rp.cam.limited(raw_t, vdp.MAX_OFFSET_MM * 0.96).astype(np.float32)

        img_u8, st_seq = student_cam.observe(obs, masks, pos, goal)
        s_latent = student.act_mean(
            torch.from_numpy(img_u8[None]), torch.from_numpy(st_seq[None])
        )[0].numpy()
        s_move = vdp.decode_offset_np(s_latent)

        gap = float(np.linalg.norm(s_move - t_move))
        use_teacher = (rng.random() < 0.30) or (gap > 0.34)
        executed = t_move if use_teacher else s_move
        interventions += int(use_teacher)

        if prior_cam is not None:
            prior_cam.record_action(executed)
        student_cam.record_action(executed)
        images.append(img_u8)
        states.append(st_seq)
        labels.append(t_move)
        risks.append(max(axial_frame_risk(obs), float(gap > 0.20)))
        return executed

    result, _, _ = aab.nav.episode(
        row, flow, team, 'rule', 12, None, rp.exp.nav.SEED + case['index'],
        first_contact_ends=True, image_guidance=guidance, active_speed_mm_s=previous.SPEED,
        reference_policy=policy,
    )
    ending = result['ending']
    meta = dict(
        index=case['index'],
        obstacles=count,
        profile=profile_idx,
        ending=ending,
        actions=len(labels),
        teacher_steps=interventions,
    )
    if ending != 'success':
        return None, meta
    return dict(
        image=np.stack(images).astype(np.uint8),
        state=np.stack(states).astype(np.float32),
        action=np.stack(labels).astype(np.float32),
        risk=np.asarray(risks, dtype=np.float32),
    ), meta


def evaluate_axial(pool, cases, out_dir, guidance, seed, path, stage):
    jobs = [
        (case, 'test', count, guidance, seed, 0, path, False)
        for case in cases
        for count in previous.COUNTS
    ]
    rows = [record for record, _ in pool.map(aab.rollout_axial_policy, jobs, chunksize=1)]
    groups = {count: rows[i::2] for i, count in enumerate(previous.COUNTS)}
    for records in groups.values():
        rp.prior.old.checked(records, cases)
    rp.exp.save(out_dir / f'{stage}_routes.json', groups)
    return groups


def pretrain_axial_critic(model, pool, train_cases, guidance, temp_weights, epochs, seed, device):
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(train_cases), size=min(320, len(train_cases)), replace=False)
    jobs = [
        (
            {k: train_cases[i][k] for k in rp.exp.ID},
            'train',
            previous.COUNTS[j % 2],
            guidance,
            seed,
            0,
            temp_weights,
            True,
        )
        for j, i in enumerate(chosen)
    ]
    results = list(pool.map(aab.rollout_axial_policy, jobs, chunksize=1))
    records, batches = zip(*results)
    img = torch.from_numpy(np.concatenate([b['image'] for b in batches])).to(device)
    st = torch.from_numpy(np.concatenate([b['state'] for b in batches])).to(device)
    ret = torch.from_numpy(np.concatenate([b['returns'] for b in batches])).to(device)
    n = len(ret)

    gpu_rng = torch.Generator(device=device).manual_seed(seed + 1)
    c_params = model.critic_parameters()
    opt = torch.optim.AdamW(c_params, lr=5.0e-4, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5.0e-5)

    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for idx in torch.randperm(n, device=device, generator=gpu_rng).split(512):
            v = model.value(img[idx], st[idx])
            loss = F.smooth_l1_loss(v, ret[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(c_params, 1.0)
            opt.step()
            loss_sum += float(loss.detach().item()) * len(idx)
        sched.step()
        if epoch in (1, 10, 20, epochs):
            print(f'Critic pretrain epoch {epoch:02d}/{epochs}, smooth_l1 {loss_sum / n:.4f}', flush=True)
    endings = dict(Counter(r['ending'] for r in records))
    print(f'Critic pretrain episodes={len(records)}, steps={n}, endings={endings}', flush=True)
    return dict(episodes=len(records), steps=n, endings=endings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--guidance', choices=('forks', 'pursuit'), required=True)
    parser.add_argument('--prior-cnn', type=Path, default=None)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--fresh-panel', type=Path, required=True)
    parser.add_argument('--demo-routes', type=int, default=512)
    parser.add_argument('--workers', type=int, default=22)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=62250)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    aab.activate_axial_benchmark()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    panel = rp.exp.load(previous.PANEL)
    fresh = rp.exp.load(args.fresh_panel)
    vdp.base_direct.audit(panel, fresh)

    full_train = panel['train']
    perm_rng = np.random.default_rng(args.seed)
    n_demo = 12 if args.smoke else min(args.demo_routes, len(full_train))
    demo_train = [full_train[i] for i in perm_rng.permutation(len(full_train))[:n_demo]]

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
            pending_pairs = [(case, count) for case in demo_train for count in previous.COUNTS]
            total_pairs = len(pending_pairs)
            chunks, safe_meta = [], []
            profile_counts = {}
            for p_idx in range(len(aab.TEACHER_PROFILES)):
                if not pending_pairs:
                    break
                jobs = [(case, count, args.guidance, p_idx, args.prior_cnn) for case, count in pending_pairs]
                next_pending = []
                rescued_here = 0
                for start in range(0, len(jobs), 256):
                    sub = jobs[start:start + 256]
                    for (case, count, _, _, _), (chunk, meta) in zip(
                        sub, pool.map(collect_axial_teacher_episode, sub, chunksize=2)
                    ):
                        if chunk is not None:
                            chunks.append(chunk)
                            safe_meta.append(meta)
                            rescued_here += 1
                        else:
                            next_pending.append((case, count))
                    print(
                        f'[{args.guidance}] Profile {p_idx} progress: '
                        f'{min(start + 256, len(jobs))}/{len(jobs)}, '
                        f'profile_safe={rescued_here}, cumulative_safe={len(chunks)}/{total_pairs}',
                        flush=True,
                    )
                profile_counts[f'profile_{p_idx}'] = rescued_here
                pending_pairs = next_pending

            demo_data = base_distill.concat_chunks(chunks)
            with demo_npz.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **demo_data)
            demo_npz.with_suffix('.tmp').replace(demo_npz)
            rp.exp.save(out / 'demonstrations.json', dict(
                guidance=args.guidance,
                debris_radius_mm=aab.DEBRIS_RADIUS_MM,
                collision_dist_mm=aab.COLLISION_DIST_MM,
                prior_cnn=str(args.prior_cnn) if args.prior_cnn else None,
                prior_cnn_sha256=rp.cam.digest(args.prior_cnn) if args.prior_cnn else None,
                total_pairs=total_pairs,
                safe_episodes=len(chunks),
                profile_counts=profile_counts,
                actions=int(len(demo_data['action'])),
                max_mm=float(np.linalg.norm(demo_data['action'], axis=1).max()),
                risk_fraction=float(demo_data['risk'].mean()),
                safe_pairs=[
                    dict(index=m['index'], obstacles=m['obstacles'], profile=m['profile'])
                    for m in safe_meta
                ],
            ))
            print(
                f'[{args.guidance}] Saved safe_demos.npz: {len(chunks)}/{total_pairs} safe episodes, '
                f'{len(demo_data["action"])} steps',
                flush=True,
            )
        else:
            with np.load(demo_npz) as d:
                demo_data = {k: d[k] for k in ('image', 'state', 'action', 'risk')}
            print(f'[{args.guidance}] Loaded cached safe_demos.npz: {len(demo_data["action"])} steps', flush=True)

        if not bc_path.exists():
            torch.manual_seed(args.seed)
            bc_model = aab.AxialDirectActorCritic().to(device)
            aab.train_axial_imitation(
                bc_model,
                demo_data,
                epochs=4 if args.smoke else 56,
                lr_start=1.0e-3,
                lr_end=4.0e-5,
                seed=args.seed,
                device=device,
            )
            vdp.save_weights(bc_model, bc_path)

        bc_val = evaluate_axial(pool, validation, out, args.guidance, args.seed, bc_path, 'validation_bc')
        bc_s96 = old.validation_score(bc_val)
        bc_s48 = vdp.subset_validation_score(bc_val, min(48, len(validation)))
        print(f'[{args.guidance}] Student BC validation: val96={bc_s96} val48={bc_s48}', flush=True)

        if not dagger_npz.exists():
            rng = np.random.default_rng(args.seed + 10)
            case_by_id = {c['index']: c for c in demo_train}
            safe_pairs = rp.exp.load(out / 'demonstrations.json')['safe_pairs']
            n_dag_pairs = min(len(safe_pairs), 12 if args.smoke else 480)
            chosen_idx = rng.choice(len(safe_pairs), size=n_dag_pairs, replace=False)
            dag_jobs = [
                (
                    case_by_id[safe_pairs[i]['index']],
                    safe_pairs[i]['obstacles'],
                    args.guidance,
                    bc_path,
                    safe_pairs[i]['profile'],
                    args.prior_cnn,
                    args.seed + 10,
                )
                for i in chosen_idx
            ]
            dag_chunks, dag_metas = [], []
            for start in range(0, len(dag_jobs), 256):
                sub = dag_jobs[start:start + 256]
                for chunk, meta in pool.map(collect_axial_dagger_episode, sub, chunksize=2):
                    dag_metas.append(meta)
                    if chunk is not None:
                        dag_chunks.append(chunk)
                print(
                    f'[{args.guidance}] DAgger progress: {min(start + 256, len(dag_jobs))}/{len(dag_jobs)}, '
                    f'safe={len(dag_chunks)}',
                    flush=True,
                )
            dag_data = base_distill.concat_chunks(dag_chunks) if dag_chunks else {
                k: demo_data[k][:0] for k in demo_data
            }
            with dagger_npz.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **dag_data)
            dagger_npz.with_suffix('.tmp').replace(dagger_npz)
            rp.exp.save(out / 'dagger_summary.json', dict(
                guidance=args.guidance,
                attempted_episodes=len(dag_jobs),
                safe_episodes=len(dag_chunks),
                actions=int(len(dag_data['action'])),
                endings=dict(Counter(m['ending'] for m in dag_metas)),
            ))
            print(
                f'[{args.guidance}] Saved safe_dagger.npz: {len(dag_chunks)}/{len(dag_jobs)} safe, '
                f'{len(dag_data["action"])} steps',
                flush=True,
            )
        else:
            with np.load(dagger_npz) as d:
                dag_data = {k: d[k] for k in ('image', 'state', 'action', 'risk')}
            print(f'[{args.guidance}] Loaded cached safe_dagger.npz: {len(dag_data["action"])} steps', flush=True)

        if not dagger_path.exists():
            combined = base_distill.concat_chunks([demo_data, dag_data])
            torch.manual_seed(args.seed + 20)
            dag_model = aab.AxialDirectActorCritic().to(device)
            dag_model.load_state_dict(torch.load(bc_path, map_location=device, weights_only=True))
            aab.train_axial_imitation(
                dag_model,
                combined,
                epochs=4 if args.smoke else 32,
                lr_start=4.0e-4,
                lr_end=3.0e-5,
                seed=args.seed + 20,
                device=device,
            )
            vdp.save_weights(dag_model, dagger_path)

        dag_val = evaluate_axial(pool, validation, out, args.guidance, args.seed, dagger_path, 'validation_dagger')
        dag_s96 = old.validation_score(dag_val)
        dag_s48 = vdp.subset_validation_score(dag_val, min(48, len(validation)))
        print(f'[{args.guidance}] Student DAgger validation: val96={dag_s96} val48={dag_s48}', flush=True)

        use_dagger = tuple(dag_s96) >= tuple(bc_s96)
        chosen_actor_path = dagger_path if use_dagger else bc_path
        chosen_name = 'student_dagger.pt' if use_dagger else 'student_bc.pt'

        if not init_path.exists():
            torch.manual_seed(args.seed + 30)
            init_model = aab.AxialDirectActorCritic(init_log_std=-2.45).to(device)
            init_model.load_state_dict(torch.load(chosen_actor_path, map_location=device, weights_only=True))
            with torch.no_grad():
                init_model.log_std.fill_(-2.45)
            temp_ckpt = out / 'critic_rollout_actor.pt'
            vdp.save_weights(init_model, temp_ckpt)
            critic_stats = pretrain_axial_critic(
                init_model,
                pool,
                full_train[:16] if args.smoke else full_train,
                args.guidance,
                temp_ckpt,
                epochs=4 if args.smoke else 28,
                seed=args.seed + 30,
                device=device,
            )
            temp_ckpt.unlink()
            vdp.save_weights(init_model, init_path)
            rp.exp.save(out / 'distill_selection.json', dict(
                guidance=args.guidance,
                chosen_actor=chosen_name,
                bc_val96=bc_s96,
                bc_val48=bc_s48,
                dagger_val96=dag_s96,
                dagger_val48=dag_s48,
                critic_pretrain=critic_stats,
                student_init_sha256=rp.cam.digest(init_path),
            ))
            print(f'[{args.guidance}] Saved student_init.pt from {chosen_name}', flush=True)


if __name__ == '__main__':
    main()
