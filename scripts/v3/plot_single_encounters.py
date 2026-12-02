"""Paired time series from the common pre-event decision; no truth overlay is fed to the policy."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.single_encounters import DEST,DT,run,read
from scripts.v3.encounter_returns import scene
from scripts.v3.learn_encounter_policy import Policy
from scripts.v3.score_encounters import case_key


def plot(name,anchor,mode,margin,oracle=None):
    fig,axes=plt.subplots(4,1,figsize=(7,6.4),sharex=True,layout='constrained')
    conditions=[('Geometry','#2469a3','prior',None),('Learned','#d96121',mode,None)]
    if oracle is not None:
        conditions.append(('Forced alternative','#348358','prior',oracle))
    step=anchor['step']
    for label,color,which,force in conditions:
        wall=[]
        res,states,data,_=run(scene(anchor),anchor['team'],anchor['flow'],anchor=anchor,
                              policy=Policy(which,margin),force=force,wall_trace=wall)
        t=(np.arange(len(data))+1-step)*DT
        end=min(6.,max(3.,(anchor['event_step']-step)*DT+3.))
        for ax,y in zip(axes,(wall,np.minimum(data[:,3],1.),data[:,0]-anchor['start_geo'])):
            ax.plot(t,y,color=color,lw=1.5,label=label)
        d,a=np.array([(s-step,v) for s,_,v in states]).T
        axes[-1].step(d*DT,a,where='post',color=color,lw=1.5)
        axes[-1].set_xlim(-.5,end)
    for ax in axes:
        ax.axvline(0,c='0.45',ls=':',lw=1)
        ax.grid(alpha=.2)
    axes[0].axhline(0,c='0.4',lw=.8)
    axes[1].axhline(.20,c='0.5',ls='--',lw=.8)
    axes[0].set_ylabel('Wall gap\n(mm)')
    axes[1].set_ylabel('Particle gap\n(mm, capped at 1)')
    axes[2].set_ylabel('Change in distance\nto target (mm)')
    axes[3].set(ylabel='Action ID',xlabel='Seconds from the matched decision',yticks=[0,3,6,9,11],ylim=(-.5,11.5))
    axes[0].legend(loc='upper right',ncol=len(conditions),fontsize=8)
    fig.suptitle(f"{name.replace('_',' ').title()}  |  {anchor['kind']}  |  {anchor['flow']}")
    fig.savefig(DEST/(name+'.pdf'))
    plt.close(fig)


def main():
    lock=json.loads((DEST/'locked.json').read_text())
    anchors={case_key(r):r for r in read(DEST/'test_anchors.jsonl')}
    rows=[r for r in read(DEST/'test_results.jsonl') if r['mode']!='prior' and r['phase']=='encounter']
    oracles=read(DEST/'test_forced_actions.jsonl')
    picked={}
    for name,old,new in [('rescued_case',False,True),('harmed_case',True,False)]:
        choices=[r for r in rows if r['baseline_safe']==old and r['safe']==new]
        if choices:
            r=min(choices,key=lambda r:(r['variant']!='natural',case_key(r)))
            picked[name]=case_key(r)
            plot(name,anchors[case_key(r)],lock['mode'],lock['margin'])
    missed={case_key(r) for r in rows if not r['baseline_safe'] and not r['safe']}
    alternatives=[r for r in oracles if r['safe'] and case_key(r) in missed]
    if alternatives:
        r=min(alternatives,key=lambda r:(r['variant']!='natural',case_key(r),r['action']))
        picked['missed_rescue']=[case_key(r),r['action']]
        plot('missed_rescue',anchors[case_key(r)],lock['mode'],lock['margin'],r['action'])
    (DEST/'example_cases.json').write_text(json.dumps(picked,indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
