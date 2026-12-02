"""Render the actual delayed tracking images, detector output, policy choices and physical obstacles."""
import csv
from collections import Counter
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from marl.image_sensing import ImageSensor
from scripts.v3.action_projection import action_grid, motion_legend, FLOW, COMMAND, CHOSEN, arrow
from marl.v3.local_camera import ACTION_SETS, FEATURE_COUNT
from scripts.v3.audit_local_decisions import DEST, inputs, decisions
from scripts.v3.full_navigation_episode import episode, scene_graph
from scripts.v3.evaluate_simultaneous_release import frozen
from scripts.v3.render_full_failures import label, TONE, INK, MUTED, BG
from scripts.v3.full_navigation_panel import OUT
import json

NAMES=['前进','短前进','后退','前进 +n','前进 +n+b','前进 +b','前进 −n+b','前进 −n','前进 −n−b','前进 −b','前进 +n−b','保持']
YELLOW='#ffdf52'
PURPLE='#b85aea'


def feature_checks(net,m,items):
    prev={}
    pairs=[]
    for _,i,h,a,_ in items:
        if i in prev and prev[i][1]!=a:
            pairs.append((h,*prev[i]))
        prev[i]=(h,a)
    groups={'goal':slice(0,3),'velocity':slice(3,6),'command':slice(6,9),'tracking':slice(9,13),
            'wall':slice(13,21),'particles':slice(21,FEATURE_COUNT),'peer':slice(FEATURE_COUNT,None)}
    out={}
    for name,sl in groups.items():
        if not pairs:
            out[name]=0
            continue
        h,past,actions=zip(*pairs)
        v=np.stack(h);v[:,:,sl]=np.stack(past)[:,:,sl]
        with torch.inference_mode():
            pred=net(torch.from_numpy(v),torch.ones((len(v),12),dtype=torch.bool))
            a=(pred[0] if m=='ppo' else pred).argmax(-1).numpy()
        out[name]=int((a==actions).sum())
    return out


def render(job,stem,net=None,folder=None,variant=""):
    folder = folder or DEST/"flow_directions"
    folder.mkdir(exist_ok=True,parents=True)
    row,rec=job
    m,seed=rec['method'],rec['seed']
    if net is None:
        net=frozen(m,seed,rec['round'])
    items=[];held=[None,None];exposures={};frames=[]
    candidates=[None,None]
    detail={}
    def remember(i,moves,goal,origin):
        candidates[i]=(moves.copy(),goal.copy(),origin.copy())
    raw_render=ImageSensor._render
    scene,_=scene_graph(json.dumps(row['task'],sort_keys=True))
    def tap(sensor,center,axes,*rest):
        img,origin=raw_render(sensor,center,axes,*rest)
        t=round(sensor.env.elapsed_s,6)
        frame=exposures.setdefault(t,{})
        view=axes[-1]-1
        i=list(np.flatnonzero(sensor.env.active[:2]))[sum(k[1]==view for k in frame)]
        # Keep one fixed display transfer for all windows. The detector runs on the original floats.
        gray=np.asarray(np.clip(img/.95*255,0,255),dtype=np.uint8).T[::-1]
        frame[i,view]=(Image.fromarray(gray),origin.copy())
        return img,origin
    def new_choice(t,i,h,a,key):
        held[i]=len(items);items.append((t,i,h,a,key))
    def capture(t,ep,est,requests,command,done):
        clock=round(est.frame_time_s,6)
        if any(j is not None and abs(items[j][0]-t)<1e-7 for j in held) or round(t*10)%4==0:
            env=ep.env
            src=exposures[clock]
            flow=env.transport.velocity_mm_s(env.positions_mm[:2],env.edges[:2],env.solution)*ep.var.q(t)
            detail[round(t,6)]=(flow,candidates.copy())
            # Truth at exposure (the older, time-aligned image). It is plotted as an evaluation annotation.
            pts,valid=truth[clock] if clock!=round(t,6) else (env.positions_mm,env.active)
            det=[[est.pos[i]+p for p,_ in sorted(est.particles[i],key=lambda v:np.linalg.norm(v[0]))[:5]] for i in range(2)]
            frames.append((t,clock,src.copy(),pts.copy(),valid.copy(),det,held.copy(),requests.copy(),command.copy(),done.copy()))
        truth[round(t,6)]=(ep.env.positions_mm.copy(),ep.env.active.copy())
        for bag in [truth,exposures]:
            for old in list(bag):
                if old<clock-.2:
                    del bag[old]
    truth={}
    with patch.object(ImageSensor,'_render',tap):
        res,_,trace=episode(row,rec['flow'],'pair',m,12,net,seed,trace=True,on_decision=new_choice,on_command=capture,on_candidates=remember)
    assert all(rec[k]==v for k,v in res.items())
    if rec.get('trace'):
        with np.load(OUT/'traces'/rec['trace']) as stored:
            assert np.array_equal(trace,stored['trace'])
    ds=decisions(net,m,items)
    for a,b in zip(items,ds):
        assert a[3]==b['action']
    # Compare outcomes when the policy always receives empty particle slots.
    masked,_,_=episode(row,rec['flow'],'pair',m,12,net,seed,ablation='no_particles')
    guards=feature_checks(net,m,items)
    summary=dict(method=m,task=row['id'],flow=rec['flow'],seed=seed,by_cluster={},
                 switch_reverted_by_previous_feature=guards,actual={k:res[k] for k in ['success','safe','time_s','wall_s','particle_s','action_counts']},
                 masked={k:masked[k] for k in ['success','safe','time_s','wall_s','particle_s','action_counts']})
    for i in (1,2):
        subset=[r for r in ds if r['cluster']==i]
        summary['by_cluster'][i]=dict(decisions=len(subset),switches=sum(r['switch'] for r in subset),
                                     detected=sum(r['n_particles']>0 for r in subset),
                                     actions=dict(Counter(NAMES[r['action']] for r in subset)))
    true_ranges = []
    by_time={round(snapshot[0],6):snapshot for snapshot in frames}
    for r in ds:
        snapshot=by_time[r['time_s']]
        pts,active=snapshot[3:5]
        p=pts[2:][active[2:]]
        if len(p):
            true_ranges.append(float(np.linalg.norm(p-pts[r['cluster']-1],axis=1).min()))
    summary['exposure_truth_nearest_mm']=min(true_ranges) if true_ranges else None
    summary['decisions_truth_within_1_5_mm']=sum(d<1.5 for d in true_ranges)
    if stem=='particle_sensitive_example':
        event=next(r for r in ds if r['n_particles'] and r['action']!=r['without_particles'])
        summary['example_decision']=event
        frames=[snap for snap in frames if event['time_s']-3<=snap[0]<=event['time_s']+5]
    (folder/(stem+'.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    axes=(0,1)
    points=scene.geometry[:,axes]
    center=(points.min(0)+points.max(0))/2
    scale=min(408/(np.ptp(points[:,0])+4),198/(np.ptp(points[:,1])+4))
    def world(p):
        return tuple(np.rint((p[:2]-center)*[scale,-scale]+[698,212]).astype(int))
    bg=Image.new('RGB',(1386,661),BG)
    d=ImageDraw.Draw(bg)
    title='IPPO12' if m=='ppo' else 'DQN12'
    label(d,20,8,title+'   局部观测与共享驱动   '+variant,24,bold=True)
    label(d,20,48,'实际检测窗口  ·  每幅 160 × 160 像素，边长 3.2 mm',15)
    label(d,79,75,'俯视 XY',15,bold=True);label(d,266,75,'侧视 XZ',15,bold=True)
    label(d,482,75,'全局俯视  ·  仿真真值',15,bold=True)
    d.rectangle((473,103,928,324),fill='white')
    for a,b in scene.probe.transport.ends:
        d.line([world(scene.geometry[a]),world(scene.geometry[b])],fill='#c6d3da',width=2)
    for i in range(2):
        x,y=world(scene.geometry[row['targets'][i]])
        d.polygon([(x,y-5),(x+5,y),(x,y+5),(x-5,y)],fill='white',outline=TONE[i])
    label(d,484,326,'紫点为活动粒子，方框为当前引导点，菱形为靶点。',14,MUTED)
    label(d,20,478,'局部图中：紫圈 = 物理粒子投影     黄十字 = 已配对的粒子检测',15)
    label(d,20,511,'灰圈为最近决策的候选参考点；橙箭头为策略选中的位移。',14,MUTED)
    label(d,947,49,'12 个动作在决策时刻的投影',20,bold=True)
    label(d,947,78,'俯视 XY（右 X / 上 Y）',14)
    label(d,1162,78,'侧视 XZ（右 X / 上 Z）',14)
    label(d,947,457,'橙框为选中动作，保持在原点显示为点',15)
    label(d,947,491,'0 前进    1 短进    2 后退    11 保持',14)
    label(d,947,522,'3–10：前进叠加八个截面偏移',14)
    label(d,947,550,'3 +n     4 +n+b     5 +b     6 −n+b',14)
    label(d,947,578,'7 −n     8 −n−b     9 −b    10 +n−b',14)
    label(d,20,624,'相机窗右下角：',15)
    label(d,136,624,'绿箭头  团位置血流真值',15,FLOW,True)
    label(d,353,624,'蓝箭头  实际共享指令',15,COMMAND,True)
    label(d,562,624,'箭头显示控制时刻的方向投影；流速为三维模长。',15,MUTED)
    times=[snapshot[0] for snapshot in frames]
    for idx,(t,clock,raw,pts,alive,det,chosen,req,cmd,done) in enumerate(frames):
        im=bg.copy();d=ImageDraw.Draw(im)
        label(d,921,13,f'控制 {t:.1f} s    图像 {clock:.1f} s',17,anchor='ra')
        flows,options=detail[round(t,6)]
        for i in range(2):
            y=104+184*i
            label(d,13,y+66,'团 '+str(i+1),17,TONE[i],True)
            for v,ax in enumerate([(0,1),(0,2)]):
                if (i,v) not in raw:
                    continue
                img,ori=raw[i,v]
                tile=img.convert('RGB')
                brush=ImageDraw.Draw(tile)
                def uv(p):
                    u,w=np.rint((p[list(ax)]-ori)/.02).astype(int)
                    return int(u),159-int(w)
                opt=options[i] if not done[i] else None
                choice=ds[chosen[i]]['action'] if opt is not None else None
                if opt:
                    moves,_,origin=opt
                    for delta in moves:
                        u,w=uv(origin+delta)
                        brush.ellipse((u-2,w-2,u+2,w+2),outline='#aeb7bb')
                    u,w=uv(origin)
                    endpoint=np.asarray(uv(origin+moves[choice]))
                    arrow(brush,(u,w),endpoint-[u,w],CHOSEN)
                for p in pts[2:][alive[2:]]:
                    u,w=uv(p)
                    if 0<=u<160 and 0<=w<160:
                        brush.ellipse((u-5,w-5,u+5,w+5),outline=PURPLE,width=1)
                for p in det[i]:
                    u,w=uv(p)
                    brush.line((u-4,w,u+4,w),fill=YELLOW);brush.line((u,w-4,u,w+4),fill=YELLOW)
                motion_legend(tile,ax,flows[i],cmd)
                im.paste(tile,(66+188*v,y))
                action_grid(d,947+215*v,y+22,opt[0] if opt else None,choice,ax)
            label(d,950,y-4,f"团 {i+1}    局部流速 {np.linalg.norm(flows[i]):.3f} mm/s",14,TONE[i],True)
            if options[i] is not None and not done[i]:
                gx,gy=world(options[i][1])
                d.rectangle((gx-4,gy-4,gx+4,gy+4),outline=TONE[i],width=2)
            for p in (pts[2:][alive[2:]] if i==0 else []):
                x,z=world(p);d.ellipse((x-2,z-2,x+2,z+2),fill=PURPLE)
            x,z=world(pts[i]);d.ellipse((x-4,z-4,x+4,z+4),fill=TONE[i])
            rr=ds[chosen[i]] if chosen[i] is not None else None
            if rr and not done[i]:
                name=NAMES[rr['action']]
                other=NAMES[rr['without_particles']]
                label(d,480,360+48*i,f"团 {i+1}   {rr['time_s']:.1f} s 选 {name}    ·    当时粒子槽 {rr['n_particles']} 个",16,TONE[i],True)
                label(d,480,385+48*i,'清空四帧粒子输入再选：'+other,14,MUTED)
            else:
                label(d,480,360+48*i,f'团 {i+1}   当前无导航请求',16,TONE[i])
        def vec(a): return '('+', '.join(f'{x:+.2f}' for x in a)+')'
        label(d,20,550,'团 1 请求  '+vec(req[0])+'     团 2 请求  '+vec(req[1]),16)
        label(d,20,581,'实际发送  '+vec(cmd),18,bold=True)
        frames[idx]=im
    path=folder/(stem+'.gif')
    # Store the timestamps from the original decision/control schedule, allowing for irregular frames.
    assert len(times)==len(frames)
    delays=[max(20,round((b-a)*250/10)*10) for a,b in zip(times,times[1:])]+[1200]
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=delays,loop=0)
    with Image.open(path) as im:
        assert im.n_frames==len(frames)
        im.seek(im.n_frames-1);im.load()
    print(stem,len(frames),guards,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    jobs=inputs()
    for row,rec in jobs:
        if rec.get('trace'):
            render((row,rec),rec['method']+'_local')
    with (DEST/'per_replay.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['method']=='dqn' and r['seed']=='41']
    if len(rows)==48:
        sample=max(rows,key=lambda r:(int(r['change_particles']),r['task'],r['flow']))
        job,=[(row,r) for row,r in jobs if (r['task'],r['flow'],r['seed'],r['method'])==(sample['task'],sample['flow'],41,'dqn')]
        render(job,'particle_sensitive_example')
