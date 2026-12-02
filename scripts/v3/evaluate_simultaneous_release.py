"""Paired deployment intervention using the frozen checkpoints from the staggered panel."""
import csv
from functools import lru_cache
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_episode import episode, model
from scripts.v3.full_navigation_panel import LEGACY, OUT, PROFILES
from scripts.v3.render_full_failures import CASES, render


@lru_cache(maxsize=10)
def frozen(method, seed, epoch):
    ck = torch.load(LEGACY/'models'/f'{method}_{seed}_r{epoch}.pt',map_location='cpu',weights_only=True)
    net = model(method,12)
    net.load_state_dict(ck['model'])
    net.eval()
    return net


def selected_video(row, old):
    return next((case for case in CASES if (row['source_task'],old['flow'],old['method'],old['seed'])==case[1:5]),None)


def replay(job):
    row, old = job
    m,s,e = old['method'],old['seed'],old['round']
    net = frozen(m,s,e) if m in ('ppo','dqn') else None
    case = selected_video(row,old)
    # The first archived motion step exposes both activity flags independently of release metadata.
    result,_,tr = episode(row,old['flow'],'pair',m,12,net,s,trace=True)
    assert tr[0,0]==0. and tr[0,1:3].all() and result['release_s']==[0.,0.]
    assert np.isclose(result['deadline_s'],old['deadline_s'])
    result.update(seed=s,round=e,source_task=row['source_task'],source_mode=row['source_mode'],
                  start_gap_mm=row['start_gap_mm'])
    if case:
        name=case[0]+'.npz'
        np.savez_compressed(OUT/'traces'/name,trace=tr)
        result['trace']=name
    return result


def render_examples(by_id,saved):
    for result in (r for r in saved if r.get('trace')):
        row=by_id[result['source_task']]
        stem,_,flow,m,s,_,subtitle=selected_video(row,result)
        title={'mpc':'视觉 MPC','ppo':'IPPO12','dqn':'DQN12'}[m]+'  ·  双团同步投放'
        case=(stem[:2]+"_"+m+"_simultaneous",row['id'],flow,m,s,title,subtitle+f"  ·  起点间距 {row['start_gap_mm']:.1f} mm")
        render(case,row,result,frozen(m,s,result['round']) if m!='mpc' else None)


def main():
    torch.set_num_threads(1)
    rows = json.loads((OUT/'panel.json').read_text())['test']
    by_id = {r['source_task']:r for r in rows}
    (OUT/'traces').mkdir(exist_ok=True)
    originals = [json.loads(line) for f in ('classical','test') for line in (LEGACY/(f+'.jsonl')).read_text().splitlines()]
    jobs = [(by_id[o['task']],o) for o in originals if o['team']=='pair']
    jobs.sort(key=lambda job: selected_video(*job) is None)
    path = OUT/'frozen_pairs.jsonl'
    def key(r):
        return (r['source_task'],r['flow'],r['method'],r['seed'])
    saved = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if any(r['task'] != by_id[r['source_task']]['id'] for r in saved):
        raise ValueError('saved results and release manifest refer to different starts')
    done = set(map(key,saved))
    todo = [(r,o) for r,o in jobs if (r['source_task'],o['flow'],o['method'],o['seed']) not in done]
    with Pool(16) as pool, path.open('a') as stream:
        for result in pool.imap_unordered(replay,todo):
            stream.write(json.dumps(result)+'\n')
            stream.flush()
            saved.append(result)
    assert len(saved)==len(set(map(key,saved)))==len(jobs)==12*len(PROFILES)*12
    metrics=[]
    for source_mode in ('nearest','all'):
        for m in ('rule','mpc','dqn','ppo'):
            for version in ('original','simultaneous'):
                if version=='original':
                    group=[o for r,o in jobs if o['method']==m and (source_mode=='all' or r['source_mode']==source_mode)]
                else:
                    group=[o for o in saved if o['method']==m and (source_mode=='all' or o['source_mode']==source_mode)]
                metrics.append(dict(panel=source_mode,method=m,release=version,runs=len(group),
                    **{k:float(np.mean([g[k] for g in group])) for k in ('safe','success','time_s','conflict')}))
    with (OUT/'paired_metrics.csv').open('w') as stream:
        table=csv.DictWriter(stream,fieldnames=metrics[0])
        table.writeheader()
        table.writerows(metrics)
    render_examples(by_id,saved)
    print('Verified all',len(saved),'paired replays')


if __name__=='__main__':
    main()
