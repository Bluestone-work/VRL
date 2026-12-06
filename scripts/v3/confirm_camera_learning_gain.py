"""Prospective replication of the two large learning effects on new route identities."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_camera_residual as run
from scripts.v3.report_camera_residual import paired

cam, exp = run.cam, run.cam.prev
OUT = run.OUT / 'replication'


def cases(pool):
    used = run.panels.blocklists()
    old = exp.load(exp.OUT/'replication/cases.json') + sum(exp.load(run.OUT/'cohorts.json').values(), [])
    for r in old:
        for key, seen in zip(run.panels.KEY, used):
            seen.add(key(r))
    path = OUT/'cases.json'
    if path.exists():
        panel = exp.load(path)
    else:
        panel = []
        start = 4219000
        local = [set(), set()]
        while len(panel) < 768:
            for r in pool.map(exp.route_info, range(start,start+192),chunksize=4):
                if any(key(r) in seen or key(r) in own for key,seen,own in zip(run.panels.KEY,used,local)):
                    continue
                panel.append(r)
                for key,own in zip(run.panels.KEY,local):
                    own.add(key(r))
                if len(panel)==768:
                    break
            start+=192
        exp.save(path,panel)
    for key,seen in zip(run.panels.KEY,used):
        keys={key(r) for r in panel}
        if len(keys)!=768 or keys & seen:
            raise ValueError('Replication cohort is not disjoint')
    return panel


def main():
    OUT.mkdir(exist_ok=True)
    primary=exp.load(run.OUT/'selection.json')['primary']
    with ProcessPoolExecutor(max_workers=18,initializer=cam.single_thread) as pool:
        panel=cases(pool)
        design=dict(arms=['prior','model_3',primary],selection='Selected after seeing first confirmation. Models frozen before this independent replication.',
                    alpha=.05,tests='Two-sided paired McNemar, Holm correction across two policies vs 9041.',
                    effect='Point gain at least 10 percentage points; report paired confidence interval separately.',
                    cases_sha256=cam.digest(OUT/'cases.json'),
                    weights={k:cam.digest(run.OUT/(k+'.pt')) for k in ('model_3',primary)})
        cam.fix_json(OUT/'protocol.json',design)
        data={k:run.eval_arm(pool,panel,'replication',k) for k in design['arms']}
    pairs={k:paired(data['prior'],data[k]) for k in ('model_3',primary)}
    low,high=sorted(pairs,key=lambda k:pairs[k]['mcnemar_p'])
    pairs[low]['holm_p']=min(1.,2*pairs[low]['mcnemar_p'])
    pairs[high]['holm_p']=max(pairs[high]['mcnemar_p'],pairs[low]['holm_p'])
    exp.save(OUT/'summary.json',pairs)
    print('replication',[(k,m['safe'],m['rescues'],m['losses']) for k,m in pairs.items()],flush=True)


if __name__=='__main__':
    main()
