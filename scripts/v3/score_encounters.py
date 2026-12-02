"""Freeze a validation-selected intervention and audit paired full-route outcomes."""
import argparse
import csv
import json
from multiprocessing import get_context
from functools import lru_cache
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.single_encounters import DEST, SINGLE, read, write, run
from scripts.v3.full_navigation_episode import model
from scripts.v3.encounter_returns import scene
from scripts.v3.learn_encounter_policy import evaluate


def case_key(r):
    return tuple(r[k] for k in ('task','team','flow','variant'))


def summary(rows):
    saved=sum(r['safe'] and not r['baseline_safe'] for r in rows)
    harmed=sum(r['baseline_safe'] and not r['safe'] for r in rows)
    return dict(n=len(rows),baseline_safe=sum(r['baseline_safe'] for r in rows),
                safe=sum(r['safe'] for r in rows),rescued=saved,harmed=harmed,net=saved-harmed,
                arrived=sum(r['success'] for r in rows),baseline_arrived=sum(r['baseline_success'] for r in rows),
                mean_time_s=sum(r['time_s'] for r in rows)/len(rows),mean_wall_s=sum(r['wall_s'] for r in rows)/len(rows),
                particle_events=sum(r['particle_events'] for r in rows),overrides=sum(r['overrides'] for r in rows))


def csvfile(name,rows):
    with (DEST/name).open('w') as f:
        table=csv.DictWriter(f,list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def subsets(g):
    yield 'all',g
    for field in ('variant','kind','flow'):
        for value in sorted({r[field] for r in g}):
            yield value,[r for r in g if r[field]==value]


def score():
    anchors=read(DEST/'validation_anchors.jsonl')
    keys={case_key(r) for r in anchors}
    result=[]
    allrows=[]
    for suffix in ('','_guarded','_contact'):
        allrows.extend(read(DEST/f'validation{suffix}_results.jsonl'))
    by_mode=sorted({(r['mode'],r['margin']) for r in allrows if r['mode']!='prior'})
    for mode,margin in by_mode:
        for phase in ('release','encounter'):
            g=[r for r in allrows if (r['mode'],r['margin'],r['phase'])==(mode,margin,phase)]
            assert len(g)==len(keys) and {case_key(r) for r in g}==keys
            for name,subset in subsets(g):
                result.append(dict(mode=mode,margin=margin,phase=phase,subset=name,**summary(subset)))
    eligible=[r for r in result if r['phase']=='release' and r['subset']=='all']
    best=max(eligible,key=lambda r:(r['net'],-r['harmed'],r['arrived'],-r['mean_time_s']))
    csvfile('validation_summary.csv',result)
    (DEST/'locked.json').write_text(json.dumps(dict(mode=best['mode'],margin=best['margin'],
                        validation_net=best['net'],validation_harmed=best['harmed']),indent=2))
    print(best,flush=True)


def oracle(job):
    a,action=job
    result,_,_,_=run(scene(a),a['team'],a['flow'],anchor=a,force=action)
    if action==a['baseline_action']:
        assert result['safe']==a['safe'] and result['success']==a['success'] and result['wall_s']==a['wall_s']
    return dict(**{k:a[k] for k in ('task','team','flow','variant','kind','baseline_action')},action=action,
                **{k:result[k] for k in ('safe','success','wall_s','particle_events','time_s')})


@lru_cache(maxsize=2)
def previous_policy(seed):
    folder=SINGLE/'bounded_dqn'
    epoch=json.loads((folder/'selected.json').read_text())[f'fork_current_bounded_dqn_{seed}']
    net=model('bounded_dqn',12)
    net.load_state_dict(torch.load(folder/f'fork_current_bounded_dqn_{seed}_r{epoch}.pt',weights_only=True))
    return net.eval()


def compare_previous(job):
    a,seed=job
    r,_,_,_=run(scene(a),a['team'],a['flow'],policy=previous_policy(seed))
    return dict(**{k:a[k] for k in ('task','team','flow','variant','kind')},seed=seed,
                baseline_safe=a['safe'],baseline_success=a['success'],
                **{k:r[k] for k in ('safe','success','wall_s','particle_events','time_s')})


def test(pool):
    lock=json.loads((DEST/'locked.json').read_text())
    anchors=read(DEST/'test_anchors.jsonl')
    g=list(pool.imap_unordered(evaluate,[(a,m,v,p) for a in anchors for m,v,p in
               [('prior',0.,'encounter'),(lock['mode'],lock['margin'],'encounter'),(lock['mode'],lock['margin'],'release')]]))
    write(DEST/'test_results.jsonl',g)
    tables=[]
    for mode,phase in (('prior','encounter'),(lock['mode'],'encounter'),(lock['mode'],'release')):
        sub=[r for r in g if (r['mode'],r['phase'])==(mode,phase)]
        assert len(sub)==len(anchors) and {case_key(r) for r in sub}=={case_key(r) for r in anchors}
        for name,ss in subsets(sub):
            tables.append(dict(mode=mode,phase=phase,subset=name,**summary(ss)))
    csvfile('test_summary.csv',tables)
    cases=[a for a in anchors if not a['safe']]
    oracle_rows=list(pool.imap_unordered(oracle,[(a,i) for a in cases for i in range(12)]))
    assert len(oracle_rows)==12*len(cases) and len({(case_key(r),r['action']) for r in oracle_rows})==len(oracle_rows)
    write(DEST/'test_forced_actions.jsonl',oracle_rows)
    previous=list(pool.imap_unordered(compare_previous,[(a,s) for a in anchors for s in (41,73)]))
    assert len(previous)==len({(case_key(r),r['seed']) for r in previous})==2*len(anchors)
    write(DEST/'previous_dqn_test.jsonl',previous)
    print('test',len(anchors),'oracle cases',len(cases),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.test:
        with get_context('fork').Pool(args.workers) as pool:
            test(pool)
    else:
        score()
