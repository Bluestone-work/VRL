"""Render the frame pair and observed rule trajectories for a paired change of outcome."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from scripts.v3 import overnight_intervention_dqn as exp

out=Path(__file__).resolve().parent
idx=280004
scene,team,flow=exp.nav.random_route(idx,'test')
i=int(team[-1])
tgt=exp.nav.scene_graph(json.dumps(scene['task'],sort_keys=True))[0].geometry[scene['targets'][i]]
fig,axes=plt.subplots(2,2,figsize=(8,7.7),layout='constrained')
records=[]
for label,color,tag in [('Target only','#c34f20','target'),('With waypoints','#1678ac','waypoints')]:
    path=[]
    frame=[]
    first={}
    def candidates(_,moves,goal,pos):
        if not first:
            first.update(moves=moves.copy(),pos=pos.copy())
    def decision(_,owner,h,act,k):
        if 'action' not in first:
            first['action']=first['moves'][act]
    def command(t,ep,est,requests,cmd,done):
        path.append(est.pos[i].copy())
        if not frame:
            frame.extend(ep.sensor.acquisitions[est.frame_time_s].frames)
    res,_,_=exp.nav.episode(scene,flow,team,'rule',12,None,exp.nav.SEED+idx,first_contact_ends=True,
                       active_speed_mm_s=1.5,image_guidance=tag,on_command=command,on_candidates=candidates,on_decision=decision)
    records.append((frame,first))
    print(tag,res['ending'],res['elapsed_s'])
    for v,g in enumerate(([0,1],[0,2])):
        image,origin=frame[v]
        ax=axes[0,v]
        if tag=='target':
            extent=[origin[0]-.01,origin[0]+(image.shape[0]-.5)*.02,
                    origin[1]-.01,origin[1]+(image.shape[1]-.5)*.02]
            ax.imshow(image.T,origin='lower',extent=extent,cmap='gray',vmin=.01,vmax=.35)
        start=first['pos'][g]
        delta=first['action'][g]
        ax.annotate('',xy=start+delta,xytext=start,arrowprops=dict(arrowstyle='->',color=color,lw=2.1))
        ax=axes[1,v]
        track=np.array(path)[:,g]
        ax.plot(*track.T,color=color,lw=2,label=label)
        ax.scatter(*track[-1],marker='x',c=color)
        if tag=='target':
            ax.scatter(*track[0],color='0.3',s=24,label='Release')
            ax.scatter(*tgt[g],color='black',marker='*',s=80,label='Target')
        ax.set_aspect('equal',adjustable='datalim')
        ax.grid(alpha=.18)
for j,coordinate in enumerate(('y','z')):
    for row in axes:
        row[j].set(xlabel='x (mm)',ylabel=f'{coordinate} (mm)')
    axes[0,j].set_title(f'Initial camera frame: x{coordinate}')
    axes[1,j].set_title(f'Camera-tracked trajectories: x{coordinate}')
for (frame,_),(other,_) in zip(records,records[1:]):
    assert all(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]) for a,b in zip(frame,other))
handles,labels=axes[1,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
fig.savefig(out/'example_280004.png',dpi=150)
