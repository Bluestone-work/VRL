"""Freeze the validated advantage estimator, then evaluate the selected policy in closed loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import collect_camera_disagreement as collection
from scripts.v3 import camera_disagreement_value as values
from scripts.v3.report_camera_residual import paired

run, rp, OUT = collection.run, collection.rp, collection.OUT
exp, cam = rp.exp, rp.cam


@lru_cache(maxsize=3)
def value(name):
    return values.Value(name, OUT / (name + '.npz'))


def branch_data(stage):
    rows = sum((exp.load(p) for p in sorted((OUT / stage).glob('branches_*.json'))), [])
    cases = exp.load(OUT / 'route_sets.json')[stage]
    if [r['case'] for r in rows] != cases:
        raise ValueError('Incomplete branch panel')
    for row in rows:
        if len(row['runs']) != len(run.WEIGHTS):
            raise ValueError('Incomplete action support')
        base = row['runs'][run.EQUAL]
        for a, r in enumerate(row['runs']):
            if any(r[k] != row['case'][k] for k in exp.ID):
                raise ValueError('Mismatched episode')
            if row['x'] is None:
                if r != base or r['prefix'] is not None:
                    raise ValueError('No-disagreement path changed')
            elif not (r['prefix'] and r['prefix'] == base['prefix'] and r['action'] == a):
                raise ValueError('Missing same-state counterfactual')
    return rows


def select():
    rows = branch_data('validation')
    base = [r['runs'][run.EQUAL] for r in rows]
    def scores(config):
        name, margin = config
        policy = value(name)
        actions = [policy.choose(r['x'], margin) if r['x'] is not None else run.EQUAL for r in rows]
        return exp.metrics(base, [r['runs'][a] for r, a in zip(rows, actions)])
    configs = [(n,m) for n in collection.VARIANTS for m in collection.MARGINS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        measures = list(pool.map(scores, configs))
    best = max(range(len(configs)), key=lambda j: exp.ranking(measures[j]))
    constants = [exp.metrics(base, [r['runs'][a] for r in rows]) for a in range(len(run.WEIGHTS))]
    action = max([run.EQUAL, 0, 1, 3, 4], key=lambda j: exp.ranking(constants[j]))
    train = branch_data('train')
    relevant = [r for r in train if r['x'] is not None]
    success = [[r['ending'] == 'success' for r in item['runs']] for item in relevant]
    oracle_rescues = sum(any(flags) and not flags[run.EQUAL] for flags in success)
    diag = dict(train_routes=len(train), triggered=len(relevant), options=sum(r['runs'][2]['decisions'] for r in train),
                eligible_options=sum(r['runs'][2]['opportunities'] for r in train),
                switches_outcome=sum(any(flags) != all(flags) for flags in success),
                oracle_rescues=oracle_rescues, possible_losses=sum(not all(f) and f[2] for f in success),
                changed_ending=sum(len({r['ending'] for r in item['runs']}) > 1 for item in relevant),
                validation_triggered=sum(r['x'] is not None for r in rows))
    paths = [Path(__file__), Path(values.__file__), OUT/'protocol.json', OUT/'route_sets.json',
             *(OUT/(name+'.npz') for name in collection.VARIANTS)]
    shards = {str(p.relative_to(OUT)):cam.digest(p) for stage in ('validation','train')
              for p in sorted((OUT/stage).glob('branches_*.json'))}
    lock = dict(primary=configs[best], constant=action, validation=[dict(name=n,margin=m,**s) for (n,m),s in zip(configs,measures)],
                validation_constants=constants, training=diag, hashes={str(p):cam.digest(p) for p in paths}, shards=shards)
    cam.fix_json(OUT/'selection.json', lock)
    print('frozen', configs[best], action, diag, flush=True)
    return lock


def test_route(job):
    case, name, margin, const = job
    base, x = run.episode(case['index'], 'test', lambda _: run.EQUAL)
    rp.prior.old.checked([base], [case])
    if x is None:
        return dict(mix=base, gate=base, constant=base)
    action = value(name).choose(x, margin)
    def replay(select, expected):
        r, check = run.episode(case['index'], 'test', select)
        if not values.np.array_equal(x, check) or r['action'] != expected:
            raise ValueError('Online gate disagrees with frozen decision')
        return r
    gate = base if action == run.EQUAL else replay(lambda s:value(name).choose(s, margin), action)
    if const in (action, run.EQUAL):
        constant = gate if const == action else base
    else:
        constant = replay(lambda _:const, const)
    return dict(mix=base, gate=gate, constant=constant)


def evaluate(lock):
    folder = OUT / 'test'
    folder.mkdir(exist_ok=True)
    cases = exp.load(OUT/'route_sets.json')['test']
    pending = []
    for j in range(0, len(cases), 16):
        path = folder / f'paired_{j:04}.json'
        if not path.exists():
            pending.append((path, cases[j:j+16]))
    jobs = [(c,*lock['primary'],lock['constant']) for _, group in pending for c in group]
    with ProcessPoolExecutor(max_workers=19, initializer=cam.single_thread) as pool:
        results = iter(pool.map(test_route, jobs))
        for path, group in pending:
            rows = [next(results) for _ in group]
            exp.save(path, rows)
            print('test', path.stem, flush=True)
    rows = sum((exp.load(p) for p in sorted(folder.glob('paired_*.json'))), [])
    data = {k:rp.prior.old.checked([r[k] for r in rows], cases) for k in ('mix','gate','constant')}
    metrics = {k:paired(data['mix'], v) for k,v in data.items()}
    diff = paired(data['constant'],data['gate'])
    activated = [r for r in rows if r['mix']['opportunities'] > 0]
    counts = [sum(r['gate']['action'] == j for r in activated) for j in range(5)]
    summary = dict(metrics=metrics, gate_vs_constant=diff, triggered=len(activated), counts=counts,
                   common_success=sum(r['mix']['ending']==r['gate']['ending']=='success' for r in rows),
                   templates=len({c['anatomy'] for c in cases}), selection=cam.digest(OUT/'selection.json'))
    exp.save(OUT/'summary.json', summary)
    fields = ['ending','actual_s','time_s','action','segment_options']
    with (OUT/'paired_cases.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow([*exp.ID, 'disagreement',*[f'{k}_{field}' for k in data for field in fields]])
        for row in rows:
            w.writerow([*(row['mix'][k] for k in exp.ID), int(row['mix']['opportunities']>0),
                        *(row[k][field] for k in data for field in fields)])
    print('test complete', metrics['gate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('select','test'))
    args = parser.parse_args()
    cam.single_thread()
    for path, sha in exp.load(OUT/'protocol.json')['sources'].items():
        if cam.digest(path) != sha:
            raise ValueError(f'Registered source changed at {path}')
    if args.stage == 'select':
        select()
    else:
        lock = exp.load(OUT/'selection.json')
        if any(cam.digest(p)!=h for p,h in lock['hashes'].items()):
            raise ValueError('Frozen weights or selection dependencies changed')
        evaluate(lock)
