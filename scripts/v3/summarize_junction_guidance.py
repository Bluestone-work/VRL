"""Verify the matched task grid, summarize clinical-proxy outcomes and switching, and render updated policies."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_panel import OUT, PROFILES
from scripts.v3.train_junction_guidance import DEST, ARMS, SEEDS, network
from scripts.v3.render_camera_decisions import render


def read(name):
    return [json.loads(s) for s in (DEST/name).read_text().splitlines()]


def summarize(group):
    actions=np.asarray([r['action_counts'] for r in group]).sum(axis=(0,1))
    return dict(n=len(group),safe=sum(r['safe'] for r in group),success=sum(r['success'] for r in group),
                time_s=np.mean([r['time_s'] for r in group]),conflict=sum(r['conflict'] for r in group),
                wall_s=np.mean([r['wall_s'] for r in group]),particles=sum(r['particle_events'] for r in group),
                switch_pct=100*sum(r['switches'] for r in group)/max(1,sum(r['comparable'] for r in group)),
                sharp_pct=100*sum(r['sharp'] for r in group)/max(1,sum(r['cmd_pairs'] for r in group)),
                hazardous_switch_pct=100*sum(r['hazard_switch'] for r in group)/max(1,sum(r['hazard_n'] for r in group)),
                dominant_action=int(actions.argmax()),dominant_pct=100*actions.max()/actions.sum())


def main():
    tests=read('test.jsonl')+read('demo_test.jsonl')
    training=read('train.jsonl')+read('demo_train.jsonl')
    panels=json.loads((DEST/'panels.json').read_text()) | json.loads((DEST/'demo_panels.json').read_text())
    groups=[]
    seed_rows=[]
    for arm in (*ARMS,'fork_bc_reward'):
        val=read(('demo_' if arm=='fork_bc_reward' else '')+'validation.jsonl')
        ids={r['id'] for r in panels[arm]['test']}
        assert not ids & {r['task'] for r in val}
        for m in ('dqn','ppo'):
            g=[r for r in tests if r['arm']==arm and r['method']==m]
            expect={(k,f,s) for k in ids for f in PROFILES for s in SEEDS}
            assert len(g)==len(expect) and {(r['task'],r['flow'],r['seed']) for r in g}==expect
            assert all(r['release_s']==[0.,0.] for r in g)
            for s in SEEDS:
                train=[r for r in training if (r['arm'],r['method'],r['seed'])==(arm,m,s)]
                assert sum(r['steps'] for r in train)==14400
                seed_rows.append(dict(arm=arm,method=m,seed=s,**summarize([r for r in g if r['seed']==s])))
            groups.append(dict(arm=arm,method=m,**summarize(g)))
    for name,records in [('paired_summary',groups),('seed_summary',seed_rows)]:
        with (DEST/(name+'.csv')).open('w') as f:
            out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
    val=read('validation.jsonl')+read('demo_validation.jsonl')
    chosen=json.loads((DEST/'selected.json').read_text()) | json.loads((DEST/'demo_selected.json').read_text())
    def validation_rank(arm,m):
        group=[r for r in val if r['arm']==arm and r['method']==m
               and r['epoch']==chosen[f"{arm}_{m}_{r['seed']}"]]
        return tuple(np.mean([r[k] for r in group])*v for k,v in
                     [('safe',1),('success',1),('conflict',-1),('time_s',-1),('wall_s',-1)])
    recommended={m:max((*ARMS,'fork_bc_reward'),key=lambda a:validation_rank(a,m)) for m in ('dqn','ppo')}
    (DEST/'validation_choice.json').write_text(json.dumps(recommended,indent=2))
    titles={'original':'原引导与奖励','fork':'分叉引导','fork_reward':'分叉引导 + 阶段奖励',
            'fork_bc_reward':'分叉引导 + 示范预训练'}
    examples=[json.loads(l) for l in (OUT/'frozen_pairs.jsonl').read_text().splitlines()]
    for old in (r for r in examples if r.get('trace') and r['method'] in ('ppo','dqn')):
        m=old['method'];arm=recommended[m]
        r,=[r for r in tests if (r['method'],r['seed'],r['flow'],r['task'],r['arm'])==
            (m,old['seed'],old['flow'],old['task'],arm)]
        row,=[t for t in panels[arm]['test'] if t['id']==r['task']]
        render((row,r),m+'_junction',network(arm,m,r['seed'],r['epoch']),DEST/'flow_directions',
               titles[arm])
    print('verified',len(tests),'pair rollouts')


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
