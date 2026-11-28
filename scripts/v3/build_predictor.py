"""Phase D4: action-conditioned displacement predictor for the candidate features.

The v2 predictor checkpoints cannot be reused (their input is the v2 observation), so the ensemble is
trained here on V3 dev rollouts. One sample per cluster per decision:

  x = 15 deployable features (estimates + preoperative map, local frame) + the candidate command sent
  y = the realised displacement over the decision horizon, in the local frame at decision time

Features come from the estimator only; the target is simulator truth, which is supervision, not an
input. Candidates are sampled (half the time the classical command, half a random candidate) so the
data covers the action set rather than one controller's trajectory.

usage: build_predictor.py collect --episodes 40 --out research/NMI_V3/RL_RESULTS/predictor
       build_predictor.py fit --data <dir>/samples.npz --out <dir>
"""
from __future__ import annotations

import argparse, json, multiprocessing as mp, sys, time, traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from marl.v3.local_rl import DECISION_STEPS, D_PRED_FEATS, K, candidates_local, predictor_features  # noqa: E402


class Collector:
    """Executor controller that samples candidates and logs (features, command) -> displacement."""

    def __init__(self, ep, ctx, seed=0):
        from scripts.benchmark_lysis import SettleGuard
        from marl.v3.coordination import StationKeeper
        from marl.v3.local_rl import FeatureBuilder
        self.ep, self.ctx = ep, ctx
        self.guard = SettleGuard(ep)
        self.fb = FeatureBuilder(ep, ctx, predictor='ls')
        self.keeper = StationKeeper(ep.n, float(ep.env.config.control_dt_s))
        self.n = ep.n
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.choice = np.zeros(self.n, int)
        self.pending = [None] * self.n
        self.rows = []

    def __call__(self, ep, est, targets, rule, hold):
        guard_local = np.asarray(self.guard(ep, est, targets, rule, hold), float)
        frames = ep.ctl.frames(est)
        self.fb.observe_motion(est, ep.sent_world)
        cand = candidates_local(guard_local)
        for i in range(self.n):
            cand[i, 3] = frames[i] @ self.keeper.command(i, est.pos[i]) if est.active[i] else 0.
        live = est.active & ~np.asarray(self.ctx['delivered'], bool)
        if self.step % DECISION_STEPS == 0 and live.any():
            obs = self.fb.build(est, frames, cand)
            P = ep.env.positions_mm[:self.n]
            for i in range(self.n):
                if not live[i]:
                    self.pending[i] = None
                    continue
                a = 0 if self.rng.random() < .5 else int(self.rng.integers(K))
                self.choice[i] = a
                cw = frames[i].T @ cand[i, a]
                mu_w, sig = self.fb.ls.predict(i, cw[None], self.fb.horizon)
                self.pending[i] = dict(x=np.concatenate([predictor_features(obs['self_'][i]), cand[i, a]]),
                                       p0=P[i].copy(), F=frames[i].copy(), step=self.step,
                                       ls=frames[i] @ mu_w[0], ls_sig=float(sig[0]))
        out = np.zeros((self.n, 3))
        for i in range(self.n):
            out[i] = cand[i, self.choice[i]] if live[i] else guard_local[i]
            if self.choice[i] != 3:
                self.keeper.release(i)
        self.step += 1
        return out

    def after_step(self, ep, out, info, ctx, newly_delivered):
        P = ep.env.positions_mm[:self.n]
        for i in range(self.n):
            r = self.pending[i]
            if r is None or self.step - r['step'] < DECISION_STEPS:
                continue
            if ep.env.active[i]:
                self.rows.append((r['x'], r['F'] @ (P[i] - r['p0']), r['ls'], r['ls_sig']))
            self.pending[i] = None

    def finish(self, summary):
        return []


def _episode(job):
    task_doc, config_row, seed = job
    try:
        from marl.v3.execute import run_configuration
        from marl.v3.scene import BaseTask, SceneBuilder
        from scripts.make_nmi_figures_v3 import config_from
        rng = np.random.default_rng(seed)
        scene = SceneBuilder(BaseTask(**task_doc['task']))
        box = []

        def factory(ep, ctx):
            c = Collector(ep, ctx, seed=seed)
            box.append(c)
            return c

        summary, _ = run_configuration(scene, config_from(config_row), local='collect',
                                       coordination='proposed:swap_only', hold_mode='station',
                                       latency_steps=int(rng.integers(1, 4)),
                                       variation=float(rng.uniform(.5, 1.)), controller_factory=factory)
        scene.close()
        rows = box[0].rows
        return dict(x=np.asarray([r[0] for r in rows], np.float32), y=np.asarray([r[1] for r in rows], np.float32),
                    ls=np.asarray([r[2] for r in rows], np.float32),
                    ls_sig=np.asarray([r[3] for r in rows], np.float32),
                    task=task_doc['base_task_hash'], n=int(summary['n_clusters']) if 'n_clusters' in summary else 0)
    except Exception:
        return dict(error=traceback.format_exc())


def collect(a):
    tasks = {t['base_task_hash']: t for t in json.loads(a.tasks.read_text())['tasks']}
    cfgs = {}
    for line in a.configs.read_text().splitlines():
        r = json.loads(line)
        if 'error' not in r and r.get('arm') == 'proposed' and 'configuration' in r and r['base_task_hash'] in tasks:
            cfgs[r['base_task_hash']] = r
    keys = sorted(cfgs)
    rng = np.random.default_rng(a.seed)
    jobs = [(tasks[keys[int(rng.integers(len(keys)))]], None, int(rng.integers(1 << 30))) for _ in range(a.episodes)]
    jobs = [(t, cfgs[t['base_task_hash']], s) for t, _, s in jobs]
    a.out.mkdir(parents=True, exist_ok=True)
    print(f'{len(jobs)} episodes over {len(keys)} configurations', flush=True)
    t0 = time.monotonic()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(_episode, jobs)
    err = [r for r in rows if 'error' in r]
    rows = [r for r in rows if 'error' not in r and len(r['x'])]
    if not rows:
        raise SystemExit('no samples:\n' + (err[0]['error'] if err else 'all episodes empty'))
    X = np.concatenate([r['x'] for r in rows]); Y = np.concatenate([r['y'] for r in rows])
    LS = np.concatenate([r['ls'] for r in rows]); SG = np.concatenate([r['ls_sig'] for r in rows])
    T = np.concatenate([[r['task']] * len(r['x']) for r in rows])
    np.savez_compressed(a.out / 'samples.npz', x=X, y=Y, ls=LS, ls_sig=SG, task=T)
    print(f'{len(X)} samples from {len(rows)} episodes ({len(err)} failed) in {time.monotonic() - t0:.0f}s '
          f'-> {a.out / "samples.npz"}', flush=True)
    print('displacement magnitude mm: mean %.3f p95 %.3f' % (float(np.linalg.norm(Y, axis=1).mean()),
                                                             float(np.percentile(np.linalg.norm(Y, axis=1), 95))))


def fit(a):
    import torch
    from marl.v3.local_rl import make_predictor_net
    d = np.load(a.data, allow_pickle=True)
    X, Y, LS, SG, T = d['x'], d['y'], d['ls'], d['ls_sig'], d['task']
    tasks = sorted(set(T.tolist()))
    rng = np.random.default_rng(0)
    hold = set(rng.permutation(tasks)[:max(1, len(tasks) // 5)].tolist())      # held-out tasks, not rows
    te = np.array([t in hold for t in T]); tr = ~te
    xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-6
    ys = float(np.abs(Y[tr]).mean() + 1e-6)
    print(f'{tr.sum()} train / {te.sum()} held-out samples, {len(tasks) - len(hold)}/{len(hold)} tasks, y scale {ys:.4f}')
    members = []
    for m in range(a.members):
        torch.manual_seed(m)
        net = make_predictor_net(X.shape[1], 6 if a.heads == 'nll' else 3)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        xt = torch.as_tensor((X[tr] - xm) / xs, dtype=torch.float32)
        yt = torch.as_tensor(Y[tr] / ys, dtype=torch.float32)
        idx = np.arange(len(xt))
        for ep in range(a.epochs):
            rng.shuffle(idx)
            tot = 0.
            for b in range(0, len(idx), 1024):
                sl = torch.as_tensor(idx[b:b + 1024])
                o = net(xt[sl])
                if a.heads == 'nll':
                    mu, logv = o[:, :3], o[:, 3:].clamp(-12., 6.)
                    loss = (.5 * ((mu - yt[sl]) ** 2 / logv.exp() + logv)).mean()
                else:
                    loss = (o - yt[sl]).pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss) * len(sl)
            if ep % 5 == 0 or ep == a.epochs - 1:
                print(f'  member {m} epoch {ep} train mse {tot / len(idx):.4f}', flush=True)
        net.eval(); members.append(net)
    with torch.no_grad():
        xe = torch.as_tensor((X[te] - xm) / xs, dtype=torch.float32)
        O = np.stack([n_(xe).numpy() for n_ in members])
    if a.heads == 'nll':
        mu_m = O[..., :3] * ys
        var = np.exp(np.clip(O[..., 3:], -12., 6.)) * ys ** 2
        mu = mu_m.mean(0); sig = np.sqrt(var.mean(0).sum(-1) + mu_m.var(0).sum(-1))
    else:
        P = O * ys
        mu, sig = P.mean(0), np.linalg.norm(P.std(0), axis=1)
    err_ens = np.linalg.norm(mu - Y[te], axis=1)
    err_ls = np.linalg.norm(LS[te] - Y[te], axis=1)
    within = np.mean(err_ens <= 2 * np.maximum(sig, 1e-9))
    within_ls = np.mean(err_ls <= 2 * np.maximum(SG[te], 1e-9))
    t0 = time.monotonic()
    with torch.no_grad():
        for _ in range(200):
            _ = [n_(xe[:K]).numpy() for n_ in members]
    per_decision_ms = (time.monotonic() - t0) / 200 * 1e3
    rep = dict(samples=int(len(X)), held_out_samples=int(te.sum()), held_out_tasks=len(hold),
               rmse_ensemble_mm=float(np.sqrt(np.mean(err_ens ** 2))), rmse_ls_mm=float(np.sqrt(np.mean(err_ls ** 2))),
               mae_ensemble_mm=float(err_ens.mean()), mae_ls_mm=float(err_ls.mean()),
               coverage_2sigma_ensemble=float(within), coverage_2sigma_ls=float(within_ls),
               sigma_mean_mm=float(sig.mean()), displacement_mean_mm=float(np.linalg.norm(Y[te], axis=1).mean()),
               inference_ms_per_decision=float(per_decision_ms), members=a.members, epochs=a.epochs,
               heads=a.heads)
    gate = rep['rmse_ensemble_mm'] < rep['rmse_ls_mm'] and .80 <= within <= .98
    rep['gate_passed'] = bool(gate)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'predictor_report.json').write_text(json.dumps(rep, indent=1))
    torch.save(dict(members=[n_.state_dict() for n_ in members], d_in=int(X.shape[1]), heads=a.heads,
                    x_mean=xm.tolist(), x_std=xs.tolist(), y_scale=ys), a.out / f'ensemble_{a.heads}.pt')
    for k, v in rep.items():
        print(f'  {k}: {v}')
    print('D4 gate:', 'PASS — wire the ensemble into the policy' if gate else 'FAIL — keep the online least squares')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--tasks', type=Path, default=ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/tasks_dev.json')
    c.add_argument('--configs', type=Path, default=ROOT / 'research/NMI_V3/CONFIGURATION_RESULTS/dev_runs.jsonl')
    c.add_argument('--episodes', type=int, default=40)
    c.add_argument('--workers', type=int, default=12)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--out', type=Path, required=True)
    f = sub.add_parser('fit')
    f.add_argument('--data', type=Path, required=True)
    f.add_argument('--members', type=int, default=3)
    f.add_argument('--epochs', type=int, default=30)
    f.add_argument('--heads', default='mse', choices=('mse', 'nll'))
    f.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    (collect if a.cmd == 'collect' else fit)(a)


if __name__ == '__main__':
    main()
