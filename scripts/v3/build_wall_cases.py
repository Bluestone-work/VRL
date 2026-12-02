"""Assemble training wall encounters and matched safe controls; keep new splits independent."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.single_encounters import DEST as ORIGINAL, TEAMS, PROFILES, extra_panel, mine, read, run, scenario, write
from scripts.v3.full_navigation_panel import TEST_ANATOMIES
from scripts.v3.score_encounters import case_key

DEST=ORIGINAL.parent/'wall_cases'


@lru_cache(maxsize=1)
def task_map():
    panels=json.loads((DEST/'panels.json').read_text())
    return {r['id']:r for group in panels.values() for r in group}


def case_scene(a):
    return scenario(task_map()[a['task']],a['team'],a['variant'])


def prepare(pool,validation_only=False):
    old=json.loads((ORIGINAL/'panel.json').read_text())
    panels={'train':sum(old.values(),[])+extra_panel(510000,TEST_ANATOMIES,('dispersed','clustered','dispersed','clustered')),
            'validation':extra_panel(520000,TEST_ANATOMIES,('dispersed','clustered','dispersed','clustered')),
            'test':extra_panel(530000,TEST_ANATOMIES,('dispersed','clustered'))}
    seeds=[r['task']['seed'] for rows in panels.values() for r in rows]
    assert len(seeds)==len(set(seeds))
    (DEST/'panels.json').write_text(json.dumps(panels))
    origins={r['id']:s for s,rows in old.items() for r in rows}
    for split,rows in panels.items():
        if validation_only and split!='validation':
            continue
        anchors=[]
        if split=='train':
            for s in old:
                anchors.extend(dict(a,split='train',source='former_'+s) for a in read(ORIGINAL/f'{s}_anchors.jsonl'))
        jobs=[(split,r,t,f,v) for r,t,f,v in product(rows,TEAMS,PROFILES,('natural','seeded_particle')) if r['id'] not in origins]
        anchors.extend(dict(a,source='new_'+split) for a in pool.imap_unordered(mine,jobs,chunksize=2) if a)
        assert len({case_key(a) for a in anchors})==len(anchors)
        write(DEST/f'{split}_anchors.jsonl',sorted(anchors,key=case_key))
        print(split,len(anchors),Counter(a['kind'] for a in anchors),flush=True)


def sample_windows():
    rng=np.random.default_rng(490)
    anchors=read(DEST/'train_anchors.jsonl')
    # Keep all wall cases (including unrescuable ones), sample clean/nearby-particle controls across sources.
    chosen=[a for a in anchors if a['kind']=='wall']
    for source in sorted({a['source'] for a in anchors}):
        for kind,n in [('clean',24),('particle_near',8),('particle_contact',8),('backslip',8)]:
            candidates=[a for a in anchors if a['source']==source and a['kind']==kind]
            chosen.extend(candidates[i] for i in sorted(rng.choice(len(candidates),min(n,len(candidates)),replace=False)))
    return chosen


def add_windows(a):
    row=case_scene(a)
    walls=[]
    result,states,series,_=run(row,a['team'],a['flow'],wall_trace=walls)
    assert result['safe']==a['safe'] and states[a['index']][:2]==(a['step'],a['digest'])
    targets=[(a['index'],'original')]
    if a['kind']=='wall':
        for lead in (3,18):  # close to contact and ahead of it
            j=max(i for i,s in enumerate(states) if s[0]<=max(0,a['event_step']-lead))
            if j not in [k for k,_ in targets]:
                targets.append((j,'late' if lead==3 else 'early'))
    elif a['safe'] and a['kind'] in ('clean','particle_near'):
        # Include controls where an uneventful trajectory comes close to the wall.
        jmin=min((i for i,s in enumerate(states)),key=lambda i:min(walls[states[i][0]:states[i][0]+15]))
        if jmin!=a['index']:
            targets.append((jmin,'close_safe'))
    out=[]
    for j,label in targets:
        step,digest,action=states[j]
        start_geo=series[step-1,0] if step else row['length_mm'][TEAMS.index(a['team'])]
        out.append(dict(a,index=j,step=step,digest=digest,baseline_action=action,start_geo=start_geo,position=label))
    return out


def branch(job):
    i,a,act,archived=job
    # For an already enumerated full-route label use the stored outcome and recompute the local trajectory.
    stop=a['step']+20 if archived is not None else None
    gaps=[]
    mask_at_anchor=[]
    counter=0
    def capture(tile,pos):
        nonlocal counter
        if counter==a['index']:
            mask_at_anchor.append(tile.local_masks(pos))
        counter+=1
    r,_,series,h=run(case_scene(a),a['team'],a['flow'],anchor=a,force=act,stop=stop,wall_trace=gaps,wall_view=capture if act==a['baseline_action'] else None)
    final=archived if archived is not None else r
    if act==a['baseline_action']:
        assert final['safe']==a['safe'] and final['success']==a['success'] and final['wall_s']==a['wall_s']
    w=series[a['step']:a['step']+20]
    return i,act,dict(safe=bool(final['safe']),arrived=bool(final['success']),wall_s=float(final['wall_s']),
        particle_events=int(final['particle_events']),time_s=float(final['time_s']),
        local_wall_s=float(w[:,1].sum()),local_min_gap=float(min(gaps[a['step']:a['step']+20])),
        progress=float(a['start_geo']-w[-1,0])),(h,mask_at_anchor[0]) if act==a['baseline_action'] else None


def label(pool):
    anchors=[a for group in pool.map(add_windows,sample_windows()) for a in group]
    write(DEST/'train_windows.jsonl',anchors)
    past={(case_key(r),r['action']):r for r in read(ORIGINAL/'test_forced_actions.jsonl')}
    jobs=[(i,a,j,past.get((case_key(a),j)) if a['position']=='original' else None)
          for i,a in enumerate(anchors) for j in range(12)]
    histories=[None]*len(anchors)
    labels=[]
    with (DEST/'action_outcomes.jsonl').open('w') as stream:
        for i,j,stats,h in pool.imap_unordered(branch,jobs,chunksize=2):
            if h is not None:
                histories[i]=h
            record=dict(window=i,action=j,**stats)
            labels.append(record)
            stream.write(json.dumps(record)+'\n')
    assert len({(r['window'],r['action']) for r in labels})==12*len(anchors)
    assert all(h is not None for h in histories)
    ordered=sorted(labels,key=lambda r:(r['window'],r['action']))
    cols={k:np.asarray([r[k] for r in ordered]).reshape(-1,12) for k in ordered[0] if k not in ('window','action')}
    np.savez_compressed(DEST/'training_set.npz',history=np.stack([h for h,_ in histories]),wall_masks=np.stack([m for _,m in histories]),**cols)
    print('training windows',len(anchors),'labels',len(labels),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--label',action='store_true')
    p.add_argument('--validation-only',action='store_true')
    p.add_argument('--workers',type=int,default=20)
    args=p.parse_args()
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    with get_context('fork').Pool(args.workers) as pool:
        if args.label:
            label(pool)
        else:
            prepare(pool,args.validation_only)
