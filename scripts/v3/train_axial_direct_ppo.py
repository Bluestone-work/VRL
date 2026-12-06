"""Train 3-seed pure continuous multi-scale CNN PPO on the repaired Poiseuille-core axial benchmark."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.v3 import axial_avoidance_benchmark as aab
from scripts.v3 import distill_axial_direct_ppo as axial_distill
from scripts.v3 import visual_direct_ppo as vdp


rp, nav, study, previous, old = vdp.rp, vdp.nav, vdp.study, vdp.previous, vdp.old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--guidance', choices=('forks', 'pursuit'), required=True)
    parser.add_argument('--initial-weights', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=150_000)
    parser.add_argument('--workers', type=int, default=7)
    parser.add_argument('--routes-per-update', type=int, default=80)
    parser.add_argument('--warmup-updates', type=int, default=2)
    parser.add_argument('--anchor-coef', type=float, default=0.75)
    parser.add_argument('--actor-lr', type=float, default=3.5e-5)
    parser.add_argument('--critic-lr', type=float, default=2.5e-4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--report-every', type=int, default=37_500)
    parser.add_argument('--fresh-panel', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--skip-test', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rp.cam.single_thread()
    aab.activate_axial_benchmark()
    torch.manual_seed(args.seed)

    panel = rp.exp.load(previous.PANEL)
    fresh = rp.exp.load(args.fresh_panel)
    vdp.base_direct.audit(panel, fresh)

    old_ids = rp.exp.load(args.original / 'protocol.json')['validation_indices']
    val_map = {c['index']: c for c in panel['validation']}
    validation = [val_map[i] for i in old_ids[:4 if args.smoke else 96]]
    test = panel['test'][:4] if args.smoke else panel['test']
    if args.smoke:
        fresh = fresh[:4]

    rp.cam.fix_json(args.out / 'protocol.json', dict(
        benchmark='Poiseuille-core axial dynamic obstacle benchmark',
        debris_radius_mm=aab.DEBRIS_RADIUS_MM,
        robot_radius_mm=aab.ROBOT_RADIUS_MM,
        collision_dist_mm=aab.COLLISION_DIST_MM,
        guidance=args.guidance,
        learner='on-policy anchored PPO with decoupled multi-scale biplane CNN + coasted PointNet actor-critic',
        seed=args.seed,
        requested_decisions=args.steps,
        period_s=vdp.PERIOD,
        max_offset_mm=vdp.MAX_OFFSET_MM,
        policy_action='three continuous coordinates, no guide/ref displacement/candidate selector/rule/shield',
        validation_96=[r['index'] for r in validation],
        validation_48=[r['index'] for r in validation[:min(48, len(validation))]],
        test=0 if args.skip_test else len(test),
        fresh=len(fresh),
        source=rp.cam.digest(__file__),
        benchmark_source=rp.cam.digest(aab.__file__),
        simulator=rp.cam.digest(nav.__file__),
        panel=rp.cam.digest(previous.PANEL),
        fresh_panel=rp.cam.digest(args.fresh_panel),
        initial_weights=rp.cam.digest(args.initial_weights),
    ))

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model = aab.AxialDirectActorCritic(init_log_std=-3.30).to(device)
    model.load_state_dict(torch.load(args.initial_weights, map_location=device, weights_only=True))
    with torch.no_grad():
        model.log_std.fill_(-3.30)
    for p in model.mode_scorer.parameters():
        p.requires_grad_(False)

    anchor = aab.AxialDirectActorCritic(init_log_std=-3.30).to(device)
    anchor.load_state_dict(torch.load(args.initial_weights, map_location=device, weights_only=True))
    with torch.no_grad():
        anchor.log_std.fill_(-3.30)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    actor_opt = torch.optim.Adam(
        list(model.actor_backbone.parameters())
        + list(model.proposal_head.parameters())
        + [model.log_std],
        lr=args.actor_lr,
        eps=1.0e-5,
    )
    critic_opt = torch.optim.Adam(model.critic_parameters(), lr=args.critic_lr, eps=1.0e-5)

    state_path = args.out / 'state.pt'
    latest = args.out / 'latest.pt'
    rng = np.random.default_rng(args.seed)
    gpu_rng = torch.Generator(device=device).manual_seed(args.seed)
    total, serial, last_val = 0, 0, 0
    best = None

    if state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(saved['model'])
        actor_opt.load_state_dict(saved['actor_opt'])
        critic_opt.load_state_dict(saved['critic_opt'])
        rng.bit_generator.state = saved['routes_rng']
        gpu_rng.set_state(saved['gpu_rng'].to(dtype=torch.uint8, device='cpu'))
        total = int(saved['total'])
        serial = int(saved['serial'])
        last_val = int(saved['last_val'])
        best = saved['best']

    vdp.save_weights(model, latest)
    train_cases = panel['train']
    started_at = total
    start_clock = time.monotonic()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=rp.cam.single_thread) as pool:
        if best is None:
            zero_ckpt = args.out / 'checkpoint_0000000.pt'
            vdp.save_weights(model, zero_ckpt)
            groups = axial_distill.evaluate_axial(
                pool, validation, args.out, args.guidance, args.seed, zero_ckpt, 'validation_0000000'
            )
            score_96 = old.validation_score(groups)
            score_48 = vdp.subset_validation_score(groups, min(48, len(validation)))
            best = dict(decisions=0, score=score_96, score_48=score_48, file=zero_ckpt.name)
            rp.exp.save(args.out / 'selection.json', best)
            print(f'[{args.guidance} seed={args.seed}] Validation 0 val96={score_96} val48={score_48}', flush=True)

        while total < args.steps:
            serial += 1
            critic_only = serial <= args.warmup_updates
            chosen = rng.choice(
                len(train_cases), size=min(args.routes_per_update, len(train_cases)), replace=False
            )
            jobs = [
                (
                    {k: train_cases[i][k] for k in rp.exp.ID},
                    'train',
                    previous.COUNTS[j % 2],
                    args.guidance,
                    args.seed,
                    serial,
                    latest,
                    True,
                )
                for j, i in enumerate(chosen)
            ]
            rollouts = list(pool.map(aab.rollout_axial_policy, jobs, chunksize=1))
            records, batches = zip(*rollouts)
            delta = sum(r['decisions'] for r in records)

            progress_frac = min(max(total / max(args.steps, 1), 0.0), 1.0)
            cur_actor_lr = args.actor_lr * (0.3 + 0.35 * (1.0 + np.cos(np.pi * progress_frac)))
            for pg in actor_opt.param_groups:
                pg['lr'] = float(cur_actor_lr) * pg.get('lr_scale', 1.0)

            epochs, loss = aab.fit_axial_ppo(
                model,
                anchor,
                actor_opt,
                critic_opt,
                batches,
                gpu_rng,
                device,
                critic_only=critic_only,
                anchor_coef=args.anchor_coef,
            )
            total += delta
            vdp.save_weights(model, latest)

            histogram = dict(Counter(r['ending'] for r in records))
            rate = (total - started_at) / max(time.monotonic() - start_clock, 0.001)
            log = dict(
                guidance=args.guidance,
                seed=args.seed,
                update=serial,
                critic_warmup=critic_only,
                decisions=total,
                new_decisions=delta,
                episodes=len(records),
                throughput=round(rate, 2),
                endings=histogram,
                loss=loss,
                epochs=epochs,
                std=[round(float(x), 4) for x in model.std().detach().cpu()],
                mean_reward=float(np.mean([r['reward'] for r in records])),
            )
            with (args.out / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(log) + '\n')
            rp.exp.save(args.out / 'progress.json', log)
            print(log, flush=True)

            due = total // args.report_every > last_val // args.report_every
            if total >= args.steps or due:
                val_ckpt = args.out / f'checkpoint_{total:07}.pt'
                vdp.save_weights(model, val_ckpt)
                groups = axial_distill.evaluate_axial(
                    pool, validation, args.out, args.guidance, args.seed, val_ckpt, f'validation_{total:07}'
                )
                score_96 = old.validation_score(groups)
                score_48 = vdp.subset_validation_score(groups, min(48, len(validation)))
                baseline = rp.exp.load(args.out / 'validation_0000000_routes.json')
                comparison = {}
                for count, rows in groups.items():
                    before = baseline[str(count)]
                    rp.prior.old.checked(rows, before)
                    paired = previous.summary(before, rows)
                    comparison[count] = dict(
                        safe=paired['safe'], rescues=paired['rescues'], losses=paired['losses']
                    )
                rp.exp.save(args.out / f'paired_init_{total:07}.json', comparison)
                last_val = total
                if tuple(score_96) > tuple(best['score']):
                    best = dict(decisions=total, score=score_96, score_48=score_48, file=val_ckpt.name)
                    rp.exp.save(args.out / 'selection.json', best)
                print(
                    f'[{args.guidance} seed={args.seed}] Validation {total} val96={score_96} val48={score_48}',
                    flush=True,
                )

            torch.save(dict(
                model=model.state_dict(),
                actor_opt=actor_opt.state_dict(),
                critic_opt=critic_opt.state_dict(),
                routes_rng=rng.bit_generator.state,
                gpu_rng=gpu_rng.get_state().cpu(),
                total=total,
                serial=serial,
                last_val=last_val,
                best=best,
            ), state_path.with_suffix('.tmp'))
            state_path.with_suffix('.tmp').replace(state_path)

        tested_at = best['decisions']
        weights = args.out / f'checkpoint_{tested_at:07}.pt'
        tested = dict(decisions=tested_at, file=weights.name, sha256=rp.cam.digest(weights))

        fresh_groups = axial_distill.evaluate_axial(
            pool, fresh, args.out, args.guidance, args.seed, weights, 'fresh'
        )
        rp.exp.save(
            args.out / 'fresh_summary.json',
            {c: previous.summary(rows, rows) for c, rows in fresh_groups.items()},
        )

        if not args.skip_test:
            test_groups = axial_distill.evaluate_axial(
                pool, test, args.out, args.guidance, args.seed, weights, 'test'
            )
            rp.exp.save(
                args.out / 'test_summary.json',
                {c: previous.summary(rows, rows) for c, rows in test_groups.items()},
            )

    rp.exp.save(args.out / 'complete.json', dict(
        guidance=args.guidance,
        decisions=total,
        tested=tested,
        best_validation=best,
        test_routes=0 if args.skip_test else len(test),
        fresh_routes=len(fresh),
    ))


if __name__ == '__main__':
    main()
