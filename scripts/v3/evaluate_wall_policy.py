"""Freeze wall interventions on validation and evaluate on held-out full routes."""
import argparse
import csv
from functools import lru_cache
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.build_wall_cases import DEST,read,write,case_scene,run,case_key
from scripts.v3.train_wall_policy import WallPolicy, SETS

MARGINS=(.25,.85)


def evaluate(job):
    anchor,version,margin,phase=job
    p=WallPolicy(version,margin)
    common=anchor if phase=='matched' else None
    r,_,_,_=run(case_scene(anchor),anchor['team'],anchor['flow'],anchor=common,policy=p,
                 wall_view=p.observe if version.endswith('_masks') else None)
    return dict(task=anchor['task'],team=anchor['team'],variant=anchor['variant'],flow=anchor['flow'],
                kind=anchor['kind'],version=version,margin=margin,phase=phase,wall_changes=p.wall_changes,first_decision=p.first_decision,
                **{k:r[k] for k in ('safe','success','wall_s','time_s','particle_events','lost')})


def groups(rows):
    yield 'all',rows
    for key in ('kind','variant','flow'):
        for name in sorted({r[key] for r in rows}):
            yield name,[r for r in rows if r[key]==name]


def summarize(rows):
    previous={(r['phase'],case_key(r)):r for r in rows if r['version']=='previous'}
    records=[]
    for version,margin,phase in sorted({(r['version'],r['margin'],r['phase']) for r in rows}):
        selected=[r for r in rows if (r['version'],r['margin'],r['phase'])==(version,margin,phase)]
        keys={k for p,k in previous if p==phase}
        assert len(selected)==len(keys) and {case_key(r) for r in selected}==keys
        for label,g in groups(selected):
            old=[previous[phase,case_key(r)] for r in g]
            win=sum(r['safe'] and not b['safe'] for r,b in zip(g,old))
            loss=sum(b['safe'] and not r['safe'] for r,b in zip(g,old))
            records.append(dict(version=version,margin=margin,phase=phase,subset=label,n=len(g),
                      previous_safe=sum(r['safe'] for r in old),safe=sum(r['safe'] for r in g),
                      saved=win,harmed=loss,net=win-loss,arrived=sum(r['success'] for r in g),
                      wall_s=np.mean([r['wall_s'] for r in g]),time_s=np.mean([r['time_s'] for r in g]),
                      particle_events=sum(r['particle_events'] for r in g),changes=sum(r['wall_changes'] for r in g)))
    return records


def write_csv(path,records):
    with path.open('w') as f:
        w=csv.DictWriter(f,list(records[0]))
        w.writeheader()
        w.writerows(records)


def rank(r):
    return (r['net'],-r['harmed'],r['arrived'],-r['wall_s'],-r['time_s'])


def forced_alternative(job):
    anchor,action=job
    r,_,_,_=run(case_scene(anchor),anchor['team'],anchor['flow'],anchor=anchor,force=action)
    if action==anchor['baseline_action']:
        assert r['safe']==anchor['safe'] and r['wall_s']==anchor['wall_s']
    return dict(task=anchor['task'],team=anchor['team'],flow=anchor['flow'],variant=anchor['variant'],
                action=action,safe=r['safe'],arrived=r['success'],wall_s=r['wall_s'])


def run_grid(pool,split):
    if split=='validation':
        configs=[('previous',0.)]+[(v,m) for v in SETS for m in MARGINS]
        phases=['release']
    else:
        lock=json.loads((DEST/'selected.json').read_text())
        configs=[('previous',0.)]+[(v,m) for v,m in lock['margins'].items()]
        phases=['release','matched']
    anchors=read(DEST/f'{split}_anchors.jsonl')
    jobs=[(a,v,m,p) for v,m in configs for a in anchors for p in phases if p=='release' or a['kind']=='wall']
    # Per-configuration files can also be produced while label fitting and scoring run separately.
    path=DEST/f'{split}_policy_runs.jsonl'
    control_path=DEST/f'{split}_previous.jsonl'
    baseline=read(control_path) if control_path.exists() else []
    prev={(case_key(r),r['phase']):r for r in baseline}
    jobs=[j for j in jobs if j[1]!='previous' or (case_key(j[0]),j[3]) not in prev]
    results=list(prev.values())
    with path.open('w') as f:
        for r in results:
            f.write(json.dumps(r)+'\n')
        for r in pool.imap_unordered(evaluate,jobs,chunksize=2):
            f.write(json.dumps(r)+'\n')
            results.append(r)
    grouped=summarize(results)
    write_csv(DEST/f'{split}_metrics.csv',grouped)
    if split=='validation':
        val=[r for r in grouped if r['phase']=='release' and r['subset']=='all' and r['version']!='previous']
        by_design={v:max((r for r in val if r['version']==v),key=rank) for v in SETS}
        # Expanded-set winner is the prospective method, small-set fit is the size control.
        best=max((r for v,r in by_design.items() if v.startswith('expanded')),key=rank)
        lock=dict(version=best['version'],margins={v:r['margin'] for v,r in by_design.items()},validation=best)
        (DEST/'selected.json').write_text(json.dumps(lock,indent=2))
        print('selected',lock,flush=True)
    else:
        oracles=list(pool.imap_unordered(forced_alternative,
                      [(a,k) for a in anchors if a['kind']=='wall' for k in range(12)],chunksize=2))
        write(DEST/'independent_wall_actions.jsonl',oracles)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=('validation','test'),required=True)
    parser.add_argument('--reference',action='store_true')
    parser.add_argument('--workers',type=int,default=20)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with get_context('fork').Pool(args.workers) as pool:
        if args.reference:
            anchors=read(DEST/f'{args.split}_anchors.jsonl')
            jobs=[(a,'previous',0.,p) for a in anchors for p in ('release','matched')
                  if p=='release' or (args.split=='test' and a['kind']=='wall')]
            write(DEST/f'{args.split}_previous.jsonl',list(pool.imap_unordered(evaluate,jobs,chunksize=2)))
        else:
            run_grid(pool,args.split)
