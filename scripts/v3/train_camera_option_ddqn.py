"""Train a camera-only Double DQN over four feedback controllers. Freeze on validation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_option_rollout as sim

cam, exp, OUT = sim.cam, sim.exp, sim.OUT
panels = sim.previous.run.panels
SEED = 8731
ROUNDS = 2
PER_ROUND = 640
MARGINS = (0., .25)
COUNTS = {'train': PER_ROUND * ROUNDS, 'validation': 256, 'test': 768}


def identity(job):
    j, split = job
    row, team, flow = exp.nav.random_route(j, split)
    i = int(team[-1])
    return dict(index=j, scene_seed=row['task']['seed'], anatomy=row['task']['anatomy'],
                start=row['starts'][i], target=row['targets'][i], flow=flow)


def cohorts(pool):
    path = OUT / 'cohorts.json'
    used = panels.blocklists()
    def add(row):
        for key, seen in zip(panels.KEY, used):
            seen.add(key(row))
    old = sim.previous.hist.OUT
    manifests = sorted(exp.nav.OUT.glob('**/replication/cases.json'))
    manifests += [sim.previous.OUT / 'new_routes.json']
    for path_old in manifests:
        for row in exp.load(path_old):
            add(row)
    for path_old in (old / 'cohorts.json', cam.OUT / 'cohorts.json'):
        for group in exp.load(path_old).values():
            for row in group:
                add(row)
    # Prior visual-model training identities as well as the historical evaluation manifests.
    for root, pattern in [(old, 'states_*.json'), (old / 'flow_options', 'train_0.json'),
                          (cam.OUT, 'model_data_*.json'), (cam.OUT, 'demo_*.json'), (cam.OUT, 'dagger_*.json'),
                          (cam.OUT, '*_train_*.json')]:
        for file in root.glob(pattern):
            for row in exp.load(file):
                add(row)
    result = exp.load(path) if path.exists() else {}
    for name, start in [('train', 6314000), ('validation', 6514000), ('test', 6614000)]:
        size = COUNTS[name]
        if name in result:
            if len(result[name]) != size:
                raise ValueError(f'Wrong panel length for {name}')
            for row in result[name]:
                if any(key(row) in seen for key, seen in zip(panels.KEY, used)):
                    raise ValueError('Overlapping routes or scene seeds')
                add(row)
            continue
        rows = []
        while len(rows) < size:
            jobs = [(j, 'train' if name == 'train' else 'test') for j in range(start, start + 192)]
            for row in pool.map(identity, jobs, chunksize=3):
                if any(key(row) in seen for key, seen in zip(panels.KEY, used)):
                    continue
                add(row)
                rows.append(row)
                if len(rows) == size:
                    break
            start += 192
        result[name] = rows
    cam.fix_json(path, result)
    return result


def checked(rows, cases):
    if any(any(r[k] != p[k] for k in exp.ID) for r, p in zip(rows, cases, strict=True)):
        raise ValueError('Route pairing changed')
    return rows


def collect(pool, rows, num, path):
    for offset in range(0, len(rows), 128):
        target = OUT / f'replay_{num}_{offset}.npz'
        subset = rows[offset:offset + 128]
        if not target.exists():
            jobs = [(p['index'], 'train', 'collect', path, 0., num) for p in subset]
            runs = list(pool.map(sim.rollout, jobs, chunksize=1))
            recs = checked([r for r, _ in runs], subset)
            exp.save(target.with_suffix('.json'), recs)
            with target.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f, **{k:np.concatenate([v[k] for _, v in runs]) for k in runs[0][1]})
            target.with_suffix('.tmp').replace(target)
            print('replay', num, offset + len(subset), 'of', len(rows), flush=True)
        checked(exp.load(target.with_suffix('.json')), subset)


def train(num):
    dest = OUT / f'round_{num}.pt'
    if dest.exists():
        return dest
    torch.manual_seed(SEED + num)
    data = {}
    for j in range(1, num + 1):
        for path in sorted(OUT.glob(f'replay_{j}_*.npz')):
            with np.load(path) as d:
                for k in d:
                    data.setdefault(k, []).append(d[k])
    data = {k: torch.from_numpy(np.concatenate(v)) for k, v in data.items()}
    net = sim.OptionQ()
    if num > 1:
        net.load_state_dict(torch.load(OUT / f'round_{num-1}.pt', weights_only=True))
    target = sim.OptionQ()
    target.load_state_dict(net.state_dict())
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.001)
    s, a, r, discount, ns = [data[k] for k in ('s', 'a', 'r', 'discount', 'next')]
    # Equal replay probability per transition. Terminal samples retain their natural frequency.
    for step in range(2400):
        i = torch.randint(len(a), (192,))
        with torch.no_grad():
            next_action = net(ns[i]).argmax(1, keepdim=True)
            future = target(ns[i]).gather(1, next_action).flatten()
            bellman = r[i] + discount[i] * future
        values = net(s[i]).gather(1, a[i, None]).flatten()
        loss = F.smooth_l1_loss(values, bellman, beta=1.5)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        optimizer.step()
        if (step + 1) % 100 == 0:
            target.load_state_dict(net.state_dict())
    torch.save(net.state_dict(), dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    print('fitted', num, len(a), 'transitions', torch.bincount(a).tolist(), flush=True)
    return dest


def evaluate(pool, cases, stage, name, mode, path=None, margin=0.):
    directory = OUT / stage
    directory.mkdir(exist_ok=True)
    target = directory / (name + '.json')
    split = 'train' if stage == 'diagnosis' else 'test'
    if not target.exists():
        jobs = [(r['index'], split, mode, str(path) if path else None, margin, 0) for r in cases]
        rows = [r for r, _ in pool.map(sim.rollout, jobs, chunksize=1)]
        exp.save(target, checked(rows, cases))
        print(stage, name, Counter(r['ending'] for r in rows), flush=True)
    return checked(exp.load(target), cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=18)
    args = ap.parse_args()
    cam.single_thread()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=cam.single_thread) as pool:
        panel = cohorts(pool)
        cam.fix_json(OUT / 'protocol.json', dict(
            method='Dueling Double DQN, actual semi-Markov option transitions, one-step off-policy Bellman targets.',
            seed=SEED, episodes_per_round=PER_ROUND, rounds=ROUNDS, margins=MARGINS, options=sim.NAMES,
            reward='-.40 * geodesic distance change - .035 * elapsed seconds - .50 * near-wall exposure seconds, terminal +12 safe, -14 collision/lost, -10 timeout.',
            discount_per_half_second=sim.DISCOUNT, actions='four camera reference updates per option, interrupt at change of sparse marker',
            comparison='primary RL vs model_3; mandatory paired RL vs passage and fixed rule controls; adoption requires positive lower paired confidence limits against all three and Holm-corrected p<.05 for each.',
            selection='maximise validation rescues minus 1.5 losses against parent, then fewer losses and shorter scored time; independent test regardless of validation outcome.',
            large_effect_pp=10, panel_sha=cam.digest(OUT / 'cohorts.json'),
            sources={Path(f).name:cam.digest(f) for f in (__file__, sim.__file__, cam.__file__, sim.PARENT, sim.PASSAGE)}))
        print('registered cohorts', {k:len(v) for k, v in panel.items()}, flush=True)
        prev = None
        for num in range(1, ROUNDS+1):
            collect(pool, panel['train'][(num-1)*PER_ROUND:num*PER_ROUND], num, str(prev) if prev else None)
            prev = train(num)
        for mode in ('parent', 'passage'):
            evaluate(pool, panel['train'][:192], 'diagnosis', mode, mode)
        val = panel['validation']
        base = evaluate(pool, val, 'validation', 'parent', 'parent')
        stats = {}
        for num in range(1, ROUNDS+1):
            for margin in MARGINS:
                name = f'round_{num}_m{margin:g}'
                recs = evaluate(pool, val, 'validation', name, 'learned', OUT / f'round_{num}.pt', margin)
                stats[name] = exp.metrics(base, recs)
        best = max(stats, key=lambda k:exp.ranking(stats[k]))
        weight, margin = best.rsplit('_m', 1)
        model = OUT / (weight + '.pt')
        cam.fix_json(OUT / 'selection.json', dict(selected=best, validation=stats, sha256=cam.digest(model),
                                                  protocol=cam.digest(OUT / 'protocol.json')))
        for mode in ('passage', 'fixed'):
            evaluate(pool, val, 'validation', mode, mode)
        # The weight, margin, and comparison family are locked before any test rollout.
        for mode in ('parent', 'passage', 'fixed', 'learned'):
            evaluate(pool, panel['test'], 'test', mode, mode, model if mode=='learned' else None, float(margin))


if __name__ == '__main__':
    main()
