"""Replay a paired rescue and regression from the last, frozen confirmation cohort."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from marl.v3.local_camera import ProjectedLumen
from scripts.v3 import visual_flow_recovery as rec
from scripts.v3.action_projection import arrow,FLOW,COMMAND
from scripts.v3.render_full_failures import label,BG,INK,MUTED
from scripts.v3.report_visual_navigation import OUT,read

def replay(record,sel,arm):
    n=rec.exp.nav
    j=record['index']
    row,team,f=n.random_route(j,'test'); i=int(team[-1])
    scene,_=n.scene_graph(json.dumps(row['task'],sort_keys=True))
    is_lumen=sel.get('study')=='lumen'
    ctl=rec.lumen.LumenTracking(sel['strength']) if is_lumen else rec.Recovery(sel['strength'],sel['ratio'])
    if is_lumen:
        corridor=rec.lumen.servo.corridor.CorridorFeatures()
        def features(*inputs):
            ctl.observe(*inputs)
            return corridor(*inputs)
        servo=ctl.control
        net=None if arm=='rule' else rec.exp.cached(sel['name'],sel['trained'])
    else:
        features,servo=ctl.features,ctl.servo
        net=None if arm=='rule' else rec.net_at(sel['trained'])
    states=[];active={}
    stock=arm=='rule'
    def decision(t,owner,h,a,k):
        active['key']=scene.geometry[row['keys'][i][k+1]].copy()
        active['action']=a
        if not stock and not is_lumen: ctl.choose(t,owner,h,a,k)
    def capture(t,ep,est,requests,command,done):
        if round(t*10)%5: return
        env=ep.env
        flow=env.transport.velocity_mm_s(env.positions_mm[i:i+1],env.edges[i:i+1],env.solution)[0]*ep.var.q(t)
        states.append(dict(t=t,p=est.pos[i].copy(),goal=active['key'],action=active['action'],
                           cmd=command.copy(),vel=est.vel[i].copy(),flow=flow,
                           particles=[est.pos[i]+offset for offset,_ in est.particles[i]],phase=0 if stock or is_lumen else ctl.phase))
    r,_,_=n.episode(row,f,team,'rule' if stock else 'dqn',12,net,n.SEED+j,
           on_decision=decision,on_command=capture,first_contact_ends=True,
           visual_features=None if stock else features,visual_servo=None if stock else servo)
    assert r['ending']==record['ending'] and r['action_counts'][i]==record['actions'] and abs(r['time_s']-record['time_s'])<1e-8
    return states,scene,r['elapsed_s']


def save(rows,sel,title,stem):
    data=[replay(r,sel,a) for r,a in zip(rows,('rule','dqn'))]
    end=max(d[2] for d in data)
    recovery=[s for s in data[1][0] if s['phase']]
    if recovery:
        start=max(0.,recovery[0]['t']-3)
    else:
        start=max(0.,min(d[2] for d in data)-11.)
    step=max(.5,np.ceil((end-start)/90*2)/2)
    marks=np.r_[np.arange(start,end,step),end]
    frames=[]
    tiles={}
    stage_names=['正常跟踪','向侧方绕行','向中心回切']
    ending_names={'success':'安全到达','collision':'首次碰撞','timeout':'超时','lost':'失团'}
    for t in marks:
        im=Image.new('RGB',(854,465),BG);d=ImageDraw.Draw(im)
        label(d,14,6,title,21,bold=True)
        label(d,14,38,f"路线 {rows[0]['index']}   ·   {rows[0]['anatomy']}   ·   {rows[0]['flow']}   ·   t = {t:.1f} s",15)
        for k,(states,scene,terminal) in enumerate(data):
            tick=min(len(states)-1,max(0,int(np.searchsorted([s['t'] for s in states],t+.001)-1)))
            s=states[tick];p=s['p']
            x0=14+k*420
            status=ending_names[rows[k]['ending']] if t+.001>=terminal else stage_names[s['phase']]
            label(d,x0,70,('局部几何规则' if k==0 else ('中线跟踪 DQN' if sel.get('study')=='lumen' else '视觉跟踪与绕行 DQN'))+'  ·  '+status,17,bold=True)
            # Reconstruct the exact registered crop from the displayed camera position, as in the rollout.
            tile=tuple(np.floor(p/18).astype(int))
            if tile not in tiles:
                tiles[tile]=ProjectedLumen(scene.geometry,scene.probe.transport.ends,scene.healthy_radius,(np.asarray(tile)+.5)*18.)
            masks=tiles[tile].local_masks(p)
            for v,axes in enumerate(((0,1),(0,2))):
                xx=x0+v*202; yy=121; width=192; mid=width/2
                label(d,xx,99,['俯视 XY   → X   ↑ Y','侧视 XZ   → X   ↑ Z'][v],13,MUTED)
                raw=np.where(masks[v][::-1,:,None],np.array([226,239,240]),np.array([70,83,94])).astype('uint8')
                tile_im=Image.fromarray(raw).resize((width,width),Image.Resampling.NEAREST)
                draw=ImageDraw.Draw(tile_im)
                project=lambda q:np.round(mid+(q-p)[list(axes)]*[1,-1]*width/3.24).astype(int)
                past=[tuple(project(a['p'])) for a in states[max(0,tick-20):tick+1]]
                if len(past)>1: draw.line(past,fill='#009293',width=2)
                for q in s['particles']:
                    x,y=project(q);draw.ellipse((x-3,y-3,x+3,y+3),outline='#8949ad',width=2)
                x,y=project(s['goal']);draw.rectangle((x-4,y-4,x+4,y+4),outline='#d65a20',width=2)
                draw.ellipse((mid-3,mid-3,mid+3,mid+3),fill='#003b46')
                for vec,color in ((s['cmd'],COMMAND),(s['flow'],FLOW)):
                    arrow(draw,(mid,mid),np.clip(vec[list(axes)],-2,2)*[31,-31],color,3)
                im.paste(tile_im,(xx,yy))
            phase=f"动作 {s['action']}　|　血流 {np.linalg.norm(s['flow']):.2f} mm/s"
            label(d,x0,318,phase,14)
            label(d,x0,341,f"本回合 {terminal:.1f} s　·　{ending_names[rows[k]['ending']]}",14,MUTED)
        label(d,14,376,'每幅是以团心估计为中心的 3.2 mm 局部管腔剪影。深青线为最近 10 s 的视觉轨迹。',15)
        label(d,14,404,'绿色箭头为模拟血流（仅回放），蓝色为发出的归一化控制指令，两者分别绘制。',15)
        label(d,14,431,'紫圈为检测到的动态粒子，橙框为当前阶段点。回合结束后保留末次观测。',14,MUTED)
        frames.append(im)
    frames[0].save(OUT/(stem+'.gif'),save_all=True,append_images=frames[1:],duration=160,loop=0,optimize=True)
    return dict(index=rows[0]['index'],replay_start_s=start,replay_end_s=end,frame_step_s=step)

def main():
    torch.set_num_threads(1)
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--study',choices=['lumen','recovery'],default='recovery')
    study=ap.parse_args().study
    if study=='lumen':
        sel=json.loads((rec.lumen.servo.corridor.OUT/'selection.json').read_text())
        sel['study']=study
        sel['strength']=json.loads((rec.lumen.OUT/'dev_selection.json').read_text())['strength']
        rule=read(rec.lumen.servo.SERVO_OUT/'confirm_stock_rule.jsonl')
        model=read(rec.lumen.OUT/f"confirm_{sel['strength']}_dqn.jsonl")
        OUT.mkdir(exist_ok=True)
        pairs=list(zip(rule,model))
        meta={}
        for label,cond,title in [
                ('rescue',lambda a,b:a['ending']=='collision' and b['safe'],'同一路线的碰撞与安全到达'),
                ('regression',lambda a,b:a['safe'] and not b['safe'],'原规则安全到达、中线跟踪 DQN 失败')]:
            example=next(pair for pair in pairs if cond(*pair))
            meta[label]=save(example,sel,title,'lumen_'+label)
        (OUT/'lumen_replay_cases.json').write_text(json.dumps(meta,indent=2))
        return
    sel=json.loads((rec.OUT/'selection.json').read_text());ratio=sel['ratio']
    rule=read(rec.OUT/f'confirm_{ratio}_stock_rule_.jsonl')
    model=read(rec.OUT/f'confirm_{ratio}_dqn_{Path(sel["trained"]).stem}.jsonl')
    wins=[(a,b) for a,b in zip(rule,model) if not a['safe'] and b['safe']]
    losses=[(a,b) for a,b in zip(rule,model) if a['safe'] and not b['safe']]
    OUT.mkdir(exist_ok=True)
    meta={}
    if wins:
        example=next((pair for pair in wins if pair[0]['ending']=='timeout' and pair[1]['recovery_actions']),wins[0])
        meta['rescue']=save(example,sel,'规则失败、新策略安全到达','rescue')
    if losses:
        meta['regression']=save(losses[0],sel,'规则安全到达、新策略失败','regression')
    (OUT/'replay_cases.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    main()
