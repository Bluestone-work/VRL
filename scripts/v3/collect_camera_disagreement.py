"""Register the disagreement experiment and collect complete terminal-return action tables."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import camera_disagreement_rollout as run

rp, OUT = run.rp, run.OUT
exp, cam = rp.exp, rp.cam
VARIANTS = ('ridge', 'forest', 'neighbors')
MARGINS = (0., .025)


def panels(pool):
    keys = rp.prior.old.panels.KEY
    used = rp.prior.old.panels.blocklists()
    def add(rows):
        for row in rows:
            for key, seen in zip(keys, used):
                seen.add(key(row))
    files = {rp.PPO.parent / 'confirmation_cases.json', rp.OUT / 'cases.json'}
    for pattern in ('new_routes.json', 'replication/cases.json'):
        files.update(exp.nav.OUT.rglob(pattern))
    for path in files:
        add(exp.load(path))
    for base in (rp.sim.OUT, cam.OUT, rp.sim.previous.hist.OUT):
        for group in exp.load(base / 'cohorts.json').values():
            add(group)
    train = exp.load(rp.sim.OUT / 'cohorts.json')['train']
    manifest = OUT / 'route_sets.json'
    rows = [] if not manifest.exists() else sum([exp.load(manifest)[stage] for stage in ('validation', 'test')], [])
    for row in rows:
        if any(key(row) in seen for key, seen in zip(keys, used)):
            raise ValueError('Cached held-out panel overlaps')
        add([row])
    index = 8154000
    while len(rows) < 1024:
        for row in pool.map(exp.route_info, range(index, index + 160), chunksize=2):
            if any(key(row) in seen for key, seen in zip(keys, used)):
                continue
            rows.append(row)
            add([row])
            if len(rows) == 1024:
                break
        index += 160
    data = dict(train=train, validation=rows[:256], test=rows[256:])
    for key in keys:
        if len({key(row) for row in train + rows}) != len(train) + 1024:
            raise ValueError('Cohort identity overlap')
    cam.fix_json(manifest, data)
    return data


def collect(pool, cases, stage):
    folder = OUT / stage
    folder.mkdir(exist_ok=True)
    waiting = []
    for j in range(0, len(cases), 16):
        path = folder / f'branches_{j:04}.json'
        if path.exists():
            rows = exp.load(path)
            rp.prior.old.checked([r['case'] for r in rows], cases[j:j+16])
        else:
            waiting.append((path, cases[j:j+16]))
    jobs = [(case, 'train' if stage == 'train' else 'test') for _, group in waiting for case in group]
    results = iter(pool.map(run.branch_route, jobs))
    for path, group in waiting:
        rows = [next(results) for _ in group]
        rp.prior.old.checked([r['case'] for r in rows], group)
        exp.save(path, rows)
        print(stage, path.stem, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    cam.single_thread()
    with ProcessPoolExecutor(max_workers=19, initializer=cam.single_thread) as pool:
        data = panels(pool)
        sources = [Path(__file__), Path(run.__file__), Path(rp.__file__), Path(rp.sim.__file__), rp.QR, rp.PPO,
                   rp.sim.PARENT, rp.sim.PASSAGE, Path('scripts/v3/full_navigation_episode.py'),
                   Path('environments/mca_physical_env.py')]
        cam.fix_json(OUT / 'protocol.json', dict(
            design='First consecutive disagreement segment per route only. QR/PPO angle >=8 degrees and displacement gap >=0.08 mm. At later disagreements revert to equal blend.',
            weights=run.WEIGHTS, baseline='Equal blend for every option. Same scene and noise seed. Single primary comparison.',
            training='Full Monte Carlo terminal returns, paired differences versus 0.5. Success +1, collision/lost -0.20, timeout 0, minus 0.02 * scored_time/deadline and 0.02 * min(near-wall exposure during segment, 2 s).',
            variants='Six estimators: ridge (z-scored, alpha 100), ExtraTrees (256 trees, min leaf 12, max_features 0.8, seed 41017), inverse-distance kNN (k=32); each with advantage margin 0 or 0.025. Same camera features for all. Ties revert to 0.5.',
            ranking='Most rescues minus 1.5 losses on validation, then fewer losses, faster mean scored time, then declaration order. Test selected learned arm even if validation is negative.',
            control='Secondary comparator: best constant weight at first disagreement segment by the same validation ranking, with equal blend first in ties.',
            primary='Fresh 768 natural-frequency routes, paired exact two-sided McNemar and paired route bootstrap CI, common-success time. No test-based reselection.',
            variants_order=VARIANTS, margins=MARGINS, panels=cam.digest(OUT/'route_sets.json'),
            sources={str(p):cam.digest(p) for p in sources}))
        for stage in ('train', 'validation'):
            collect(pool, data[stage], stage)


if __name__ == '__main__':
    main()
