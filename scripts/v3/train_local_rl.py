"""Phase D3-D5: train the variable-size, interaction-aware local policy on the dev split.

Training distribution (registered in research/NMI_V3/LOCAL_INTERACTION_RL.md):
  scenes       dev base tasks only (seeds 3100000000+); the script refuses to start if any training
               task hash appears in the validation or test task sets
  configurations  the Phase B planner's proposed arm on those tasks, so N = 1..4 as the planner chose
  latency      image latency sampled from {1, 2, 3} control steps per episode
  variation    patient-level variation sampled from [0.5, 1.0] per episode
The policy picks one of K candidates every DECISION_STEPS control steps; the chosen command still
passes the full safety layer (gate / station hold, wall SDF projection, spacing shield), so the arm is
comparable with the rule-based controllers by construction (tests/test_v3_local_rl.py).

PPO with duration-weighted GAE (marl.measured_marl.temporal_gae, gamma and lambda per control step),
one episode per worker process, policy weights broadcast as a state dict each iteration.
"""
from __future__ import annotations

import argparse, io, json, multiprocessing as mp, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from marl.v3.local_rl import ABLATIONS, DECISION_STEPS, make_policy  # noqa: E402

GAMMA, LAM = .995, .95


def _episode(job):
    """Run one episode and return (trajectories, summary). Trajectories are per-cluster lists."""
    task_doc, config_row, weights, seed, latency, variation, variant, mode, pred, ens_path = job
    try:
        import torch
        from marl.v3.execute import run_configuration
        from marl.v3.local_rl import RLController, make_policy
        from marl.v3.scene import BaseTask, SceneBuilder
        from scripts.make_nmi_figures_v3 import config_from
        torch.set_num_threads(1)
        ens = None
        if pred == 'ensemble' and ens_path:
            from marl.v3.local_rl import EnsemblePredictor
            ens = EnsemblePredictor(ens_path)
        policy = make_policy(variant)
        if weights is not None:
            policy.load_state_dict(torch.load(io.BytesIO(weights), map_location='cpu'))
        policy.eval()
        scene = SceneBuilder(BaseTask(**task_doc['task']))
        cfg = config_from(config_row)
        box = []

        def factory(ep, ctx):
            c = RLController(ep, ctx, policy, mode=mode, record=True, seed=seed, predictor=pred, ensemble=ens,
                             interaction_reward=variant != 'no_interaction_reward')
            box.append(c)
            return c

        summary, _ = run_configuration(scene, cfg, local='rl', coordination='proposed:swap_only',
                                       hold_mode='station', latency_steps=latency, variation=variation,
                                       controller_factory=factory)
        traj = box[0].trajectories                      # set by RLController.finish via run_configuration
        scene.close()
        return dict(traj=traj, summary=summary, base_task_hash=task_doc['base_task_hash'],
                    anatomy=task_doc['task']['anatomy'], n=cfg.n, latency=latency, variation=variation)
    except Exception:
        return dict(error=traceback.format_exc())


def _batches(traj_rows, batch, rng):
    """Flatten per-cluster trajectories into tensors with duration-weighted advantages."""
    from marl.measured_marl import temporal_gae
    S, NB, M, C, A, LOGP, ADV, RET = [], [], [], [], [], [], [], []
    for row in traj_rows:
        for seq in row['traj']:
            recs = [dict(value=t['v'], reward=t['r'], done=t['done'], duration=DECISION_STEPS) for t in seq]
            adv, ret = temporal_gae(recs, 0., GAMMA, LAM)
            for t, a_, r_ in zip(seq, adv, ret):
                S.append(t['s']); NB.append(t['nb']); M.append(t['m']); C.append(t['c'])
                A.append(t['a']); LOGP.append(t['logp']); ADV.append(float(a_)); RET.append(float(r_))
    if not S:
        return None
    import torch
    d = dict(s=torch.as_tensor(np.asarray(S, np.float32)), nb=torch.as_tensor(np.asarray(NB, np.float32)),
             m=torch.as_tensor(np.asarray(M, np.float32)), c=torch.as_tensor(np.asarray(C, np.float32)),
             a=torch.as_tensor(np.asarray(A, np.int64)), logp=torch.as_tensor(np.asarray(LOGP, np.float32)),
             adv=torch.as_tensor(np.asarray(ADV, np.float32)), ret=torch.as_tensor(np.asarray(RET, np.float32)))
    d['adv'] = (d['adv'] - d['adv'].mean()) / d['adv'].std().clamp(min=1e-6)
    idx = rng.permutation(len(S))
    return [{k: v[torch.as_tensor(idx[i:i + batch])] for k, v in d.items()} for i in range(0, len(S), batch)]


def _update(policy, opt, mbs, epochs=4, clip=.2, vf=.5, ent=.01):
    import torch
    stats = []
    for _ in range(epochs):
        for mb in mbs:
            logits, value = policy(mb['s'], mb['nb'], mb['m'], mb['c'])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(mb['a'])
            ratio = (logp - mb['logp']).exp()
            pl = -torch.min(ratio * mb['adv'], ratio.clamp(1 - clip, 1 + clip) * mb['adv']).mean()
            vl = (value - mb['ret']).pow(2).mean()
            e = dist.entropy().mean()
            loss = pl + vf * vl - ent * e
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), .5); opt.step()
            stats.append((float(pl), float(vl), float(e), float((ratio - 1).abs().mean())))
    m = np.mean(stats, 0)
    return dict(policy_loss=float(m[0]), value_loss=float(m[1]), entropy=float(m[2]), ratio_dev=float(m[3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=Path, required=True, help='dev task set')
    ap.add_argument('--configs', type=Path, required=True, help='Phase B runs on those tasks')
    ap.add_argument('--config-arm', default='proposed')
    ap.add_argument('--holdout-sets', type=Path, nargs='*', default=[], help='task sets the training scenes must not touch')
    ap.add_argument('--variant', default='full', choices=list(ABLATIONS))
    ap.add_argument('--iterations', type=int, default=50)
    ap.add_argument('--episodes-per-iter', type=int, default=16)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--timeout', type=float, default=1800.)
    ap.add_argument('--predictor', default='ls', choices=('ls', 'ensemble'))
    ap.add_argument('--ensemble', default='', help='path to the frozen ensemble blob (predictor=ensemble)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.predictor == 'ensemble' and not a.ensemble:
        raise SystemExit('--predictor ensemble needs --ensemble <blob.pt>')
    import torch
    tasks = {t['base_task_hash']: t for t in json.loads(a.tasks.read_text())['tasks']}
    forbidden = set()
    for f in a.holdout_sets:
        forbidden |= {t['base_task_hash'] for t in json.loads(Path(f).read_text())['tasks']}
    overlap = sorted(set(tasks) & forbidden)
    if overlap:
        raise SystemExit(f'{len(overlap)} training tasks appear in a held-out set, e.g. {overlap[:3]}')
    cfgs = {}
    for line in a.configs.read_text().splitlines():
        r = json.loads(line)
        if 'error' not in r and r.get('arm') == a.config_arm and 'configuration' in r and r['base_task_hash'] in tasks:
            cfgs[r['base_task_hash']] = r
    keys = sorted(cfgs)
    if not keys:
        raise SystemExit(f'no {a.config_arm} configurations for these tasks in {a.configs}')
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    policy = make_policy(a.variant)
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    ctx = mp.get_context('spawn')
    log = (a.out / f'train_{a.variant}_s{a.seed}.jsonl').open('a')
    print(f'{len(keys)} training configurations ({a.config_arm}), variant {a.variant}, seed {a.seed}, '
          f'predictor {a.predictor}', flush=True)
    for it in range(a.iterations):
        buf = io.BytesIO(); torch.save(policy.state_dict(), buf); w = buf.getvalue()
        jobs = []
        for e in range(a.episodes_per_iter):
            h = keys[int(rng.integers(len(keys)))]
            lat = 1 if a.variant == 'no_randomisation' else int(rng.integers(1, 4))
            var = .75 if a.variant == 'no_randomisation' else float(rng.uniform(.5, 1.))
            jobs.append((tasks[h], cfgs[h], w, int(rng.integers(1 << 30)), lat, var, a.variant, 'sample',
                         a.predictor, a.ensemble))
        t0 = time.monotonic()
        with ctx.Pool(min(a.workers, len(jobs))) as pool:
            rows = pool.map(_episode, jobs)
        err = [r for r in rows if 'error' in r]
        rows = [r for r in rows if 'error' not in r]
        if not rows:
            raise SystemExit('every episode failed:\n' + err[0]['error'])
        mbs = _batches(rows, a.batch, rng)
        stats = _update(policy, opt, mbs) if mbs else {}
        s = [r['summary'] for r in rows]
        rec = dict(iteration=it, episodes=len(rows), errors=len(err), seconds=round(time.monotonic() - t0, 1),
                   transitions=sum(len(x) for r in rows for x in r['traj']),
                   success=float(np.mean([x['success'] for x in s])),
                   safe_success=float(np.mean([x['safe_success'] for x in s])),
                   T_last=float(np.mean([x['T_last_deadline_scored_s'] for x in s])),
                   violation=float(np.mean([x['spacing_violation_pair_s'] for x in s])),
                   lost=float(np.mean([x['lost_any'] for x in s])),
                   candidate_counts=np.sum([x['candidate_counts'] for x in s], 0).tolist(), **stats)
        log.write(json.dumps(rec) + '\n'); log.flush()
        print(f"[{it + 1}/{a.iterations}] success {rec['success']:.2f} safe {rec['safe_success']:.2f} "
              f"T {rec['T_last']:.0f}s viol {rec['violation']:.2f} ent {rec.get('entropy', float('nan')):.3f} "
              f"{rec['seconds']}s errors {len(err)}", flush=True)
        torch.save(policy.state_dict(), a.out / f'policy_{a.variant}_s{a.seed}.pt')
    log.close()


if __name__ == '__main__':
    main()
