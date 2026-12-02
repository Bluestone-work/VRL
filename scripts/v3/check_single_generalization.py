"""Freeze new task seeds, select one model family on validation and compare with fixed forward."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3 import train_single_navigation as single
from scripts.v3.full_navigation_panel import TEST_ANATOMIES, BaseTask, candidates, identify, separated_row
from scripts.v3.summarize_single_navigation import read, metrics, write


ROOT = single.DEST


def panel():
    rows=[]
    for i,anatomy in enumerate(TEST_ANATOMIES):
        for j,pattern in enumerate(('dispersed','clustered')):
            task=BaseTask(anatomy,310000+100*i+j,2,pattern,'weak',split='single_holdout')
            nearest,=[r for r in candidates(vars(task)) if r['mode']=='nearest']
            nearest['id']=identify(nearest)
            row=separated_row(nearest,10.,'junction','current_preview')
            if row is None:
                raise ValueError(f'no registered release locations for {task}')
            rows.append(row)
    old=json.loads((single.DEST/'panels.json').read_text())['fork_current']
    assert not {r['base'] for rows_ in old.values() for r in rows_} & {r['base'] for r in rows}
    assert not {r['task']['seed'] for rows_ in old.values() for r in rows_} & {r['task']['seed'] for r in rows}
    return rows


def choose():
    ranks={}
    rounds={}
    for folder in (ROOT, ROOT/'candidate_dqn', ROOT/'bounded_dqn'):
        rows=read(folder/'validation.jsonl')
        selected=json.loads((folder/'selected.json').read_text())
        for arm,method in {(r['arm'],r['method']) for r in rows}:
            chosen={s:selected[f'{arm}_{method}_{s}'] for s in single.SEEDS}
            g=[r for r in rows if (r['arm'],r['method'])==(arm,method) and chosen[r['seed']]==r['round']]
            assert len(g)==36
            ranks[arm,method]=single.rank(g)
            rounds[arm,method]=chosen
    best=max(sorted(ranks),key=ranks.get)
    return *best,rounds[best]


def replay_holdout(job):
    a,row,t,f,m,s,e = job
    method = 'candidate_dqn' if m=='prior' else m
    single.DEST = ROOT/method if method in ('candidate_dqn','bounded_dqn') else ROOT
    r = single.replay(('fork_current' if m=='prior' else a,row,t,f,method,s,e))
    r['method'] = m
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    root=single.DEST
    if args.freeze:
        (root/'holdout_panel.json').write_text(json.dumps(panel()))
        sys.exit(0)
    torch.set_num_threads(1)
    rows=json.loads((root/'holdout_panel.json').read_text())
    arm,method,epochs=choose()
    (root/'recommended.json').write_text(json.dumps(dict(arm=arm,method=method,rounds=epochs),indent=2))
    jobs=[(arm,r,t,f,m,s,e) for r in rows for t in single.TEAMS for f in single.PROFILES
          for m,s,e in [('forward',0,0),('prior',single.SEEDS[0],0),*((method,s,e) for s,e in epochs.items())]]
    def test_key(r):
        return r['task'],r['team'],r['flow'],r['method'],r['seed'],r['round'],r['arm'] if r['method'] not in ('forward','prior') else None
    path=root/'holdout_test.jsonl'
    memo={test_key(r):r for r in read(path)} if path.exists() else {}
    wanted=[]
    missing=[]
    for a,r,t,f,m,s,e in jobs:
        key=(r['id'],t,f,m,s,e,a if m not in ('forward','prior') else None)
        wanted.append(key)
        if key not in memo:
            missing.append((a,r,t,f,m,s,e))
    with get_context('fork').Pool(args.workers) as pool, path.open('a') as out:
        for r in pool.imap_unordered(replay_holdout,missing):
            single.record(out,r)
            out.flush()
            memo[test_key(r)]=r
    result=[memo[key] for key in wanted]
    summary=[]
    for m in ('forward','prior',method):
        for label in ('all',*single.PROFILES):
            g=[r for r in result if r['method']==m and label in ('all',r['flow'])]
            assert len(g)==len(rows)*2*(4 if label=='all' else 1)*(1 if m in ('forward','prior') else 2)
            summary.append(dict(method=m,subset=label,**metrics(g)))
    write('holdout_metrics.csv',summary)
