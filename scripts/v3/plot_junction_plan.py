"""Draw the original/revised preoperative guides for one held-out route, in XY and XZ."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.v3.train_junction_guidance import DEST, scene_graph


def main():
    arms=json.loads((DEST/'panels.json').read_text())
    counts=[]
    examples=[]
    for old,new in zip(arms['original']['test'],arms['fork']['test']):
        scene,g=scene_graph(json.dumps(new['task'],sort_keys=True))
        for i,path in enumerate(new['paths']):
            junc=[s for s in path if g.degree[s]>=3]
            oldkeys=old['keys'][i]; newkeys=new['keys'][i]
            exits=new['exit_stations'][i]
            assert set(junc)<=set(oldkeys) and set(junc)<=set(newkeys)
            assert set(exits)<=set(newkeys)
            counts.append(dict(task=new['id'],cluster=i+1,old=len(oldkeys),new=len(newkeys),
                               forks=len(junc),interior_forks=sum(k not in (path[0],path[-1]) for k in junc),
                               exit_marks=len(exits)))
            examples.append((len(exits),len(junc),new['id'],i,old,new))
    (DEST/'plan_audit.json').write_text(json.dumps(counts,indent=2))
    _,_,_,i,old,new=max(examples,key=lambda r:r[:4])
    scene,g=scene_graph(json.dumps(new['task'],sort_keys=True))
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'font.size':10})
    fig,axs=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
    path=new['paths'][i]
    for col,r in enumerate([old,new]):
        for n,ax in enumerate(axs[:,col]):
            axes=[0,n+1]; pts=scene.geometry[:,axes]
            ax.add_collection(LineCollection(pts[scene.probe.transport.ends],colors='#c9d3d8',linewidths=1.1))
            ax.plot(*pts[path].T,color='#387480',lw=1.8)
            ax.scatter(*pts[r['keys'][i]].T,facecolors='white',edgecolors='#387480',s=32,label='局部引导点')
            forks=[s for s in path if g.degree[s]>=3]
            ax.scatter(*pts[forks].T,c='#ae3d58',marker='^',s=64,label='分叉站')
            if col:
                exits=r['exit_stations'][i]
                ax.scatter(*pts[exits].T,c='#e38b36',marker='s',s=35,label='出口确认点')
            ax.scatter(*pts[[path[0]]].T,c='#22364a',marker='x',s=55,label='起点')
            ax.scatter(*pts[[path[-1]]].T,c='#22364a',marker='*',s=100,label='靶点')
            low=pts[path].min(axis=0)-2; high=pts[path].max(axis=0)+2
            ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),xlabel='X (mm)',ylabel=('Y','Z')[n]+' (mm)')
            ax.set_aspect('equal',adjustable='box')
            if n==0: ax.set_title(('原关键点','分叉、出口与弯段引导')[col])
    h,l=axs[1,1].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=5,frameon=False)
    fig.suptitle(f"{new['task']['anatomy']}  ·  团 {i+1}  ·  同一路线")
    for ext in ('png','pdf'):
        fig.savefig(DEST/f'junction_plan.{ext}',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    main()
