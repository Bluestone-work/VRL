"""Replay the first 128 confirmation routes at weak and step inflow with frozen policies."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.report_camera_residual import cam, exp, OUT, paired


def replay(job):
    index, policy, flow = job
    row, team, _ = exp.nav.random_route(index,'test')
    model = None if policy == 'prior' else str(OUT / (policy+'.pt'))
    # Change only the profile in the already generated scene; use the production actor and physics.
    with patch.object(exp.nav,'random_route',return_value=(row,team,flow)):
        result,_ = cam.run_episode((index,'test','prior' if model is None else 'actor',model,0))
    return result


def main():
    panel = exp.load(OUT/'cohorts.json')['confirmation'][:128]
    dest = OUT/'same_route_flow'
    dest.mkdir(exist_ok=True)
    policies = ('prior','model_3')
    profiles = ('weak','jump')
    results = {}
    with ProcessPoolExecutor(max_workers=8, initializer=cam.single_thread) as pool:
        for policy in policies:
            registered = {r['index']:r for r in exp.load(OUT/'confirmation'/f'{policy}.json')}
            for flow in profiles:
                path = dest/f'{policy}_{flow}.json'
                if not path.exists():
                    exp.save(path,list(pool.map(replay,[(p['index'],policy,flow) for p in panel],chunksize=2)))
                rows = exp.load(path)
                for p, r in zip(panel,rows,strict=True):
                    if r['flow']!=flow or any(r[k]!=p[k] for k in exp.ID if k!='flow'):
                        raise ValueError('Changed route identity')
                    if registered[r['index']]['flow']==flow and r!=registered[r['index']]:
                        raise ValueError('Nominal-profile replay changed')
                results[policy,flow]=rows
    flips = [i for i,(a,b) in enumerate(zip(results['prior','weak'], results['prior','jump']))
             if a['ending']=='success' and b['ending']!='success']
    saved = sum(results['model_3','jump'][i]['ending']=='success' for i in flips)
    summary=dict(each_flow={f:paired(results['prior',f],results['model_3',f]) for f in profiles},
                 failed_only_after_jump=len(flips), rescued_after_jump=saved, routes=len(panel))
    exp.save(dest/'summary.json',summary)
    print('new failures after flow step',len(flips),'rescued',saved, flush=True)


if __name__=='__main__':
    main()
