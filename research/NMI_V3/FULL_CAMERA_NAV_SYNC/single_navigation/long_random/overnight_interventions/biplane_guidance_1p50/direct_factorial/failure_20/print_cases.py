"""Create the printable casebook from frozen-policy and counterfactual replays."""
from collections import Counter
from pathlib import Path
import csv, gzip, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import fontManager, FontProperties
from replay import HERE, ROOT, ARMS, LABEL, END, FLOW, PHASE

font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'pdf.fonttype':42,'font.size':10})
NAMES={'coronary_rca':'右冠状动脉','popliteal_calf_dvt':'腘静脉／小腿静脉','coronary_lm_bifurcation':'左主干冠脉分叉','carotid_bifurcation':'颈动脉分叉','renal_artery':'肾动脉','ica_terminus_t':'颈内动脉末端','mca_m1_lvo':'大脑中动脉 M1','iliac_may_thurner':'髂静脉','basilar_vertebral':'椎基底动脉'}

def fmt(a):
    return {0:'前进',1:'短进',2:'后退',11:'保持'}.get(a,'侧向候选')+f'({a})'

def build():
    with gzip.open(HERE/'replays.json.gz','rt') as f: cases=json.load(f)
    archive={a:{r['index']:r for r in json.loads((ROOT/f'forks_dqn_{a}/confirm.json').read_text())} for a in ARMS}
    with PdfPages(HERE/'失败场景20例.pdf') as pdf, (HERE/'逐例结果.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=None
        for num,c in enumerate(cases,1):
            r=c['ref']; arm=c['arm']; s=c['steps']; f=c['frames']; end=s[-1]; p=c['pivot']; d=f[p]
            acts=r['action_counts']; hp=acts[-1]/len(f); ph=c['prior']['wall_phase']
            event=('触壁' if r['wall'] else '碰粒子') if r['ending']=='collision' else END[r['ending']]
            rc=c['alternatives']; ok=[x['action'] for x in rc if x['ending']=='success']
            count=Counter(x['ending'] for x in rc)
            if r['wall']: evidence=PHASE[ph]+f"触壁，末次选点为{fmt(f[-1]['a'])}。"
            elif r['particle']: evidence=f"首次碰到游离粒子，终止步未触壁，末次选点为{fmt(f[-1]['a'])}。"
            elif r['ending']=='lost': evidence=f"从边界节点 {end['exit']} 离开，目标为 {r['target']}；{acts[-1]}/{len(f)} 次选择保持。"
            else: evidence=f"保持 {acts[-1]}/{len(f)} 次，最长连续 {c['hold_run']} 次；到时仍距终点 {end['remain']:.2f} mm。"
            matched='　'.join(LABEL[a]+' '+END[archive[a][r['index']]['ending']] for a in ARMS)
            ab='　'.join(END[k]+f' {count[k]}' for k in ('success','collision','timeout','lost') if count[k])
            remain=np.array([x['remain'] for x in s]); speed=np.array([x['flow_speed'] for x in s])
            aligned=int(c['prior']['repeat_hold_aligned']); near=int(c['prior']['repeat_hold_near'])
            summary={'序号':num,'路线':r['index'],'开始':r['start'],'目标':r['target'],'模型':LABEL[arm],'模型回合':c['epoch'],'血管':NAMES[r['anatomy']],'血流':FLOW[r['flow']],'终止':event,'实际终止秒':round(c['elapsed'],2),'时限秒':round(c['deadline'],2),'剩余路径毫米':round(end['remain'],2),'最短剩余毫米':round(min(c['length'],remain.min()),2),'最后局部流速毫米每秒':round(speed[-1],3),'全程局部峰值流速':round(speed.max(),3),'结局证据':evidence,'进叉数':c['prior']['entered'],'错出叉数':c['prior']['wrong'],'最长连续保持':c['hold_run'],'近叉重复保持中有对准候选次数':aligned,'近叉重复保持次数':near,'干预秒':d['t'],'原动作':d['a'],'替代后成功数':len(ok),'成功替代动作':str(ok),'替代后全部结局':ab,'同路线四组结果':matched}
            if writer is None:writer=csv.DictWriter(out,summary);writer.writeheader()
            writer.writerow(summary)
            fig=plt.figure(figsize=(8.27,11.69))
            fig.subplots_adjust(left=.10,right=.94,top=.84,bottom=.25)
            grid=fig.add_gridspec(3,2,height_ratios=[1.15,1.15,.95],hspace=.56,wspace=.32)
            fig.text(.08,.956,f"{num:02d}　{NAMES[r['anatomy']]} · {event}",fontsize=19,weight='bold')
            fig.text(.08,.92,f"路线 {r['index']}　节点 {r['start']} → {r['target']}　｜　{LABEL[arm]}　｜　{FLOW[r['flow']]}流工况")
            fig.text(.08,.886,f"实际终止 {c['elapsed']:.1f} s / 时限 {c['deadline']:.1f} s　　剩余路径 {end['remain']:.2f} mm　　{len(f)} 次选点")
            points=np.array([c['start']]+[x['p'] for x in s]); route=np.array(c['route'])
            forkpoints=np.array([route[c['nodes'].index(k)] for k in c['forks']])
            mask=np.unpackbits(np.frombuffer(bytes.fromhex(c['mask']),np.uint8))[:2*81**2].reshape(2,81,81)
            moves=np.array(d['candidates'])
            for col,axes in enumerate(((0,1),(0,2))):
                x,y=axes; proj=('XY','XZ')[col]
                ax=fig.add_subplot(grid[0,col]); ax.plot(route[:,x],route[:,y],color='#aaa',ls='--',lw=2,label='计划路线')
                if len(forkpoints): ax.scatter(forkpoints[:,x],forkpoints[:,y],s=20,facecolors='none',edgecolors='#555')
                ax.plot(points[:,x],points[:,y],color='#176c88',lw=1.5,label='实际轨迹')
                ax.scatter(route[-1,x],route[-1,y],s=80,marker='*',c='#5d812a');ax.scatter(points[0,x],points[0,y],s=25,facecolors='white',edgecolors='#176c88')
                ax.scatter(points[-1,x],points[-1,y],s=45,marker='x',c='#cf472e');ax.set_aspect('equal',adjustable='datalim');ax.set_title(f'{proj} 轨迹（mm）')
                ax.tick_params(labelsize=8)
                ax=fig.add_subplot(grid[1,col]);ax.imshow(mask[col],origin='lower',extent=(-1.62,1.62,-1.62,1.62),cmap='Greys_r',vmin=0,vmax=1)
                ax.scatter(moves[:,x],moves[:,y],s=22,facecolors='none',edgecolors='#2094c4')
                ax.scatter(*moves[d['a'],[x,y]],marker='x',c='#df5026',s=62)
                ax.set_title(f'{proj} 决策时的管腔分割（mm）');ax.tick_params(labelsize=8)
            ax=fig.add_subplot(grid[2,:]);t=[0]+[x['t'] for x in s];ax.plot(t,np.r_[c['length'],remain],color='#176c88')
            for k,fr in enumerate(f):
                if fr['a']==11: ax.axvspan(fr['t'],f[k+1]['t'] if k+1<len(f) else c['elapsed'],color='#e9b661',alpha=.35,lw=0)
            ax.axvline(d['t'],ls='--',lw=1,color='#c34c37');ax.set(xlabel='仿真时间（s）',ylabel='沿血管至终点（mm）')
            fig.text(.08,.205,evidence,fontsize=11)
            fig.text(.08,.178,f"单次改选　{d['t']:.1f} s，原选{fmt(d['a'])}，分别试遍其余 11 个动作后沿用原策略。")
            fig.text(.08,.153,ab+'　'+('可到达的动作编号 '+', '.join(map(str,ok)) if ok else ''))
            fig.text(.08,.127,'原策略同路线　'+matched)
            fig.text(.08,.089,'轨迹图　虚线为计划路线，蓝线为回放，空心点为起点或分叉，星为目标，红叉为终止。',fontsize=8)
            fig.text(.08,.069,'双目图　窗口中心为相机估计位置，蓝圈为候选投影，红叉为所选位移。曲线底色表示保持，虚线为改选时刻。',fontsize=8)
            fig.text(.08,.046,'按失败类型选例，每模型五条。单次改选使用同一场景种子，与原回合逐一比较。',fontsize=8)
            pdf.savefig(fig);plt.close(fig)

if __name__=='__main__':build()
