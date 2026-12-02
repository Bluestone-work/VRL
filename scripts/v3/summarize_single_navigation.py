"""Audit single-only training, compare matched tests and plot validation learning curves."""
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.train_single_navigation import DEST, PROFILES, SEEDS, TEAMS, check_single, rank


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def write(name,rows):
    with (DEST/name).open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def metrics(rows):
    counts=np.asarray([r['action_counts'] for r in rows]).sum(axis=(0,1))
    return dict(n=len(rows), safe=sum(r['safe'] for r in rows), arrived=sum(r['success'] for r in rows),
                mean_time_s=np.mean([r['time_s'] for r in rows]), mean_wall_s=np.mean([r['wall_s'] for r in rows]),
                particle_events=sum(r['particle_events'] for r in rows), lost=sum(r['lost'] for r in rows),
                forward_pct=100*counts[0]/counts.sum())


def subsets(rows):
    yield 'all',rows
    for f in PROFILES:
        yield f,[r for r in rows if r['flow']==f]
    for upstream in (0,1):
        yield ('upstream' if upstream else 'no_upstream'),[r for r in rows if bool(r['up_mm'][0])==upstream]
    for seed in sorted({r['seed'] for r in rows}):
        yield f'seed_{seed}',[r for r in rows if r['seed']==seed]


def charts(curves,forward):
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.8),sharex=True,sharey=True,layout='constrained')
    names={'dqn':'DQN','ppo':'PPO','candidate_dqn':'Candidate DQN','bounded_dqn':'Bounded DQN'}
    for arm,m in sorted({(r['arm'],r['method']) for r in curves}):
        g=[r for r in curves if (r['arm'],r['method'])==(arm,m)]
        label=names[m]+' / '+('stage' if arm=='fork_reward' else 'flow')
        for ax,metric in zip(axs,['safe','arrived']):
            y=[100*sum(r[metric] for r in g if r['round']==k)/sum(r['n'] for r in g if r['round']==k)
               for k in (0,5,10,15)]
            ax.plot([0,16,32,48],y,'o-',label=label,ms=4)
    for ax,metric,title in zip(axs,['safe','arrived'],['Contact-free arrival','Target arrival']):
        ax.axhline(100*forward[metric]/forward['n'],ls='--',color='0.45',label='Always forward')
        ax.set(title=title,xlabel='Training steps (thousands)',ylim=(-3,103),xticks=[0,16,32,48])
        ax.grid(axis='y',alpha=.25)
    axs[0].set_ylabel('Validation rate (%)')
    axs[1].legend(loc='lower right',fontsize=7)
    fig.savefig(DEST/'validation_training.pdf')
    plt.close(fig)


def main():
    all_metrics,curves,audit,matched=[],[],[],[]
    results={}
    forward=read(DEST/'test_baselines.jsonl')
    tests=json.loads((DEST/'panels.json').read_text())['fork_current']['test']
    expected=set(product([r['id'] for r in tests],TEAMS,PROFILES))
    def key(r):
        return (r['task'],r['team'],r['flow'])
    for folder in (DEST,DEST/'candidate_dqn',DEST/'bounded_dqn'):
        panels=json.loads((folder/'panels.json').read_text())
        val=read(folder/'validation.jsonl')
        training=read(folder/'train.jsonl')
        updates=read(folder/'updates.jsonl')
        chosen=json.loads((folder/'selected.json').read_text())
        panel=next(iter(panels.values()))
        assert not (set(r['id'] for r in panel['test']) & set(r['id'] for r in panel['train']+panel['validation']))
        test=read(folder/'test.jsonl')
        for r in val+training+test:
            check_single(r)
        if folder==DEST:
            for method,seed in product(('dqn','ppo'),SEEDS):
                left,right=[torch.load(folder/f'{arm}_{method}_{seed}_r0.pt',weights_only=True)
                            for arm in ('fork_reward','fork_current')]
                assert all(torch.equal(t,right[k]) for k,t in left.items())
        for a,m,s in sorted({(r['arm'],r['method'],r['seed']) for r in training}):
            def group(rows):
                return [r for r in rows if (r['arm'],r['method'],r['seed'])==(a,m,s)]
            g=group(training)
            u=group(updates)
            assert len(u)==15 and sum(r['steps'] for r in u)==sum(r['steps'] for r in g)==48000
            assert all(r['optimizer_steps']>0 and r['weight_delta_l2']>0 for r in u)
            assert set((r['task'],r['team'],r['flow']) for r in g)==set(product(
                [r['id'] for r in panel['train']],TEAMS,('weak','strong','pulse')))
            exposure=defaultdict(int)
            for r in g:
                exposure[key(r)]+=r['steps']
            assert set(exposure.values())=={800}
            assert len(group(test))==len(expected) and {key(r) for r in group(test)}==expected
            local_val=group(val)
            assert len(local_val)==18*4 and {(r['task'],r['team'],r['flow'],r['round']) for r in local_val}==set(product(
                [r['id'] for r in panel['validation']],TEAMS,('weak','strong','pulse'),(0,5,10,15)))
            chosen_rd=chosen[f'{a}_{m}_{s}']
            assert chosen_rd==max((5,10,15), key=lambda k:rank([r for r in local_val if r['round']==k]))
            assert {r['round'] for r in group(test)}=={chosen_rd}
            before,after=[torch.load(folder/f'{a}_{m}_{s}_r{k}.pt',weights_only=True) for k in (0,chosen_rd)]
            delta=sum(float((after[k]-v).square().sum()) for k,v in before.items())**.5
            assert delta>0 and np.isfinite(delta)
            audit.append(dict(arm=a,method=m,seed=s,training_steps=48000,recorded_decisions=sum(r['learning_decisions'] for r in g),
                              optimizer_updates=sum(r['optimizer_steps'] for r in u),selected_round=chosen_rd,
                              weight_change_l2=delta))
            for epoch in (0,5,10,15):
                curves.append(dict(arm=a,method=m,seed=s,round=epoch,**metrics([r for r in local_val if r['round']==epoch])))
            results.setdefault((a,m),[]).extend(group(test))
    for m in ('forward','rule'):
        results['reference',m]=[r for r in forward if r['method']==m]
    results['initial','candidate_dqn']=read(DEST/'candidate_dqn'/'initial_test.jsonl')
    for (a,m),g in results.items():
        for subset,rows in subsets(g):
            all_metrics.append(dict(arm=a,method=m,subset=subset,**metrics(rows)))
        if a in ('initial','reference'):
            assert len(g)==len(expected) and {key(r) for r in g}==expected
            for r in g:
                check_single(r)
            continue
        refs={'forward':results['reference','forward']}
        if a=='fork_current' and ('fork_reward',m) in results:
            refs['stage']=results['fork_reward',m]
        if m in ('candidate_dqn','bounded_dqn'):
            refs['prior']=results['initial','candidate_dqn']
        for ref,base in refs.items():
            anchors={(key(r),r['seed'] if ref=='stage' else 0):r for r in base}
            for metric in ('safe','success'):
                pairs=[(r[metric],anchors[key(r),r['seed'] if ref=='stage' else 0][metric]) for r in g]
                matched.append(dict(arm=a,method=m,reference=ref,metric=metric,n=len(pairs),
                                    added=sum(x and not y for x,y in pairs),lost=sum(y and not x for x,y in pairs)))
    write('test_metrics.csv',all_metrics)
    write('paired_changes.csv',matched)
    write('validation_curve.csv',curves)
    write('training_audit.csv',audit)
    charts(curves,metrics([r for r in read(DEST/'validation_baselines.jsonl') if r['method']=='forward']))


if __name__=='__main__':
    main()
