"""Reproduce three held-out cases and animate verified post-step physical states."""
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v3.full_navigation_episode import episode, scene_graph
from scripts.v3.run_full_navigation import load_net
from scripts.v3.full_navigation_panel import OUT

CASES = [
    ("01_mpc_wall", "196803f3b9c9eab6b6bd", "weak", "mpc", 0, "先到靶的团随后触壁", "视觉 MPC  ·  颈内动脉末端  ·  弱稳态"),
    ("02_ippo_exit", "196803f3b9c9eab6b6bd", "jump", "ppo", 41, "团距冲突后有团退出", "IPPO12  ·  颈内动脉末端  ·  3 秒时流量升至 8 倍"),
    ("03_dqn_timeout", "0715781d3207bbe53878", "jump", "dqn", 41, "两团均未在截止前到靶", "DQN12  ·  髂静脉  ·  3 秒时流量升至 8 倍"),
]
INK, MUTED, ALERT = "#152e42", "#576b7a", "#c32943"
TONE = ["#007b8b", "#b36c00"]
BG = "#f3f6f7"
W, H = 900, 586


@lru_cache(None)
def font(size, bold):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{style}.ttc", size, index=2)


def label(d, x, y, value, size=16, color=INK, bold=False, anchor="la"):
    d.text((x,y), value, font=font(size,bold), fill=color, anchor=anchor)


def project(view, focus):
    xy = focus[:,view]
    center = (xy.min(0)+xy.max(0))*.5
    scale = min(390/max(np.ptp(xy[:,0])+3, 8), 203/max(np.ptp(xy[:,1])+3, 8))

    def pixel(x):
        return tuple(np.rint((x[list(view)]-center)*[scale,-scale]+[211,139]).astype(int))
    return pixel, scale


def arrow(d, p, vec):
    v = np.asarray(vec)*[1,-1]*24
    if np.linalg.norm(v)<3:
        return
    tip = np.asarray(p)+v
    unit = v/np.linalg.norm(v)
    normal = np.array([-unit[1],unit[0]])
    d.line([p,tuple(tip)], fill=INK,width=2)
    d.polygon([tuple(tip),tuple(tip-6*unit+3*normal),tuple(tip-6*unit-3*normal)], fill=INK)


def base_view(scene,row,radii,view,pixel,scale):
    im = Image.new("RGB",(422,276),"white")
    d = ImageDraw.Draw(im)
    points = list(map(pixel,scene.geometry))
    for a,b in scene.probe.transport.ends:
        width = max(2,round(scale*(radii[a]+radii[b])))
        d.line([points[a],points[b]],fill="#e0e7eb",width=width)
        x,y=points[a]; rad=round(scale*radii[a])
        d.ellipse((x-rad,y-rad,x+rad,y+rad),fill="#e0e7eb")
    for a,b in scene.probe.transport.ends:
        d.line([points[a],points[b]],fill="#b9c7ce")
    return im


def draw_view(base, view, pixel, row, scene, pos, active, times, command, walls, conflict, i):
    im=base.copy()
    d=ImageDraw.Draw(im)
    for j,c in enumerate(TONE):
        trail=[pixel(x) for x in pos[:i+1,j][active[:i+1,j]]]
        if len(trail)>1:
            d.line(trail,fill=c,width=2)
        x,y=pixel(scene.geometry[row["targets"][j]])
        d.polygon([(x,y-8),(x+8,y),(x,y+8),(x-8,y)],fill="white",outline=c,width=2)
        label(d,x+9,y-19,f"T{j+1}",13,c,True)
    if conflict[i]>1e-9:
        d.line([pixel(pos[i,0]),pixel(pos[i,1])],fill=ALERT,width=2)
    for j,c in enumerate(TONE):
        if not active[i,j] and (i==0 or not active[i-1,j]):
            continue
        x,y=pixel(pos[i,j])
        if active[i,j]:
            if walls[i,j]>1.e-10:
                d.ellipse((x-10,y-10,x+10,y+10),outline=ALERT,width=3)
            d.ellipse((x-6,y-6,x+6,y+6),fill=c,outline="white",width=1)
            arrow(d,(x,y),command[i,list(view)])
        else:
            d.line((x-6,y-6,x+6,y+6),fill=ALERT,width=3)
            d.line((x-6,y+6,x+6,y-6),fill=ALERT,width=3)
    label(d,12,6,"俯视 XY" if view==(0,1) else "侧视 XZ",15,MUTED,True)
    return im


def render(case,row,record,net=None):
    stem,_,flow,method,seed,title,subtitle=case
    scene,_=scene_graph(json.dumps(row["task"],sort_keys=True))
    pos=[scene.geometry[row["starts"]].copy()]
    times=[0.]; active=[[s == 0. for s in record["release_s"]]]; walls=[[0.,0.]]; conflict=[0.]
    radius=[]
    def observe(env,wall,violation):
        times.append(env.elapsed_s)
        pos.append(env.positions_mm[:2].copy())
        active.append(env.active[:2].copy())
        walls.append(np.array(wall).copy())
        conflict.append(violation)
        if not radius:
            radius.append(env.solution["radius_mm"].copy())
    if net is None and method not in ("mpc","rule"):
        net=load_net(method,seed,record["round"])
    result,_,tr=episode(row,flow,"pair",method,12,net,seed,trace=True,on_step=observe)
    assert all(record[k]==v for k,v in result.items())
    with np.load(OUT/"traces"/record["trace"]) as archive:
        assert np.array_equal(tr,archive["trace"])
    pos,times,active,walls,conflict=map(np.asarray,(pos,times,active,walls,conflict))
    assert np.allclose([walls.sum(),conflict.sum()],[result["wall_s"],result["violation_s"]])
    command=np.vstack([np.zeros(3),tr[:,9:12]])
    focus=np.vstack([scene.geometry[row["paths"][0]+row["paths"][1]],pos.reshape(-1,3)])
    views=[]
    for view in [(0,1),(0,2)]:
        pixel,scale=project(view,focus)
        views.append((base_view(scene,row,radius[0],view,pixel,scale),view,pixel))
    cumulative=np.cumsum(walls,axis=0)
    duration=times[-1]
    events=[(0.,"团 1 释放"),(result["release_s"][1],"团 2 释放")]
    if flow=="jump":
        events.append((3.,"流量升至 8 倍"))
    for j,t in enumerate(result["arrival_s"]):
        if t is not None:
            events.append((t,f"团 {j+1} 首次到靶"))
    for j in range(2):
        ix=np.flatnonzero(walls[:,j]>1e-9)
        if len(ix):
            events.append((times[ix[0]],f"首次记录团 {j+1} 触壁"))
    ix=np.flatnonzero(conflict>1e-9)
    if len(ix):
        events.append((times[ix[0]],"首次记录两团间距小于 2 mm"))
    if result["lost"]:
        final=f"团 {np.flatnonzero(active[-2] & ~active[-1])[0]+1} 退出血管，任务终止"
    elif result["success"]:
        final="两团均安全到靶" if result["safe"] else "两团均到靶，存在接触"
    else:
        n = sum(t is not None for t in result["arrival_s"])
        final=f"到达截止时间，已有 {n}/2 团到靶"
    if result["release_s"]==[0.,0.]:
        events=[(t,m) for t,m in events if t!=0.] + [(0.,f"同时投放，三维间距 {row['start_gap_mm']:.1f} mm")]
    events=sorted((t,msg) for t,msg in events if t is not None)
    indices=set(range(0,len(times),4)) | {len(times)-1}
    indices.update(min(len(times)-1,np.searchsorted(times,t-1e-8)) for t,_ in events)
    indices=sorted(indices)
    frames=[]
    for i in indices:
        t=times[i]
        im=Image.new("RGB",(W,H),BG)
        d=ImageDraw.Draw(im)
        label(d,24,10,title,27,bold=True)
        label(d,25,53,subtitle,16,MUTED)
        label(d,875,18,f"{t:05.1f} / {duration:.1f} s",21,anchor="ra",bold=True)
        for k,(base,view,pixel) in enumerate(views):
            v=draw_view(base,view,pixel,row,scene,pos,active,times,command,walls,conflict,i)
            im.paste(v,(24+430*k,88))
        label(d,24,369,"● 团 1    ◇ T1",16,TONE[0],True)
        label(d,169,369,"● 团 2    ◇ T2",16,TONE[1],True)
        label(d,313,369,"箭头  共享指令投影",15)
        label(d,501,369,"红圈  本步触壁",15,ALERT)
        label(d,655,369,"红线  本步出现间距冲突",15,ALERT)
        msg='   ·   '.join(f"{et:.1f} s  {m}" for et,m in events if et<=t+1e-8)
        # Keep the two most recent events, giving the final outcome its own line.
        msg='   ·   '.join(msg.split('   ·   ')[-2:])
        label(d,24,407,msg,17,bold=True)
        gap=np.linalg.norm(pos[i,0]-pos[i,1]) if active[i].all() else None
        label(d,24,449,f"累计触壁   团 1  {cumulative[i,0]:.1f} s     团 2  {cumulative[i,1]:.1f} s",17)
        gaptext="—" if gap is None else f"{gap:.2f} mm"
        label(d,494,449,f"三维团距  {gaptext}     累计冲突  {conflict[:i+1].sum():.1f} s",16)
        d.rounded_rectangle((24,493,875,500),radius=3,fill="#dce3e8")
        if t>0:
            d.rectangle((24,493,24+int(851*t/duration),500),fill="#477184")
        label(d,24,516,final if i==len(times)-1 else "仿真真值回放  ·  靶点与团体标记放大显示",17,ALERT if i==len(times)-1 else MUTED,True)
        label(d,875,550,"灰色为血管投影  ·  时间为仿真秒",13,MUTED,anchor="ra")
        frames.append(im)
    out=OUT/"failure_gifs"
    out.mkdir(exist_ok=True)
    delays=[max(20,round((times[b]-times[a])*250/10)*10) for a,b in zip(indices,indices[1:])]+[2400]
    if result["release_s"]==[0.,0.]:
        delays[0] += 1200  # Hold the true zero-time frame so both release sites are visible.
    path=out/(stem+".gif")
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=delays,loop=0,optimize=True)
    with Image.open(path) as check:
        assert check.n_frames==len(indices)
        check.seek(check.n_frames-1)
        check.load()
    print(stem,final,events, "frames",len(indices),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    panel={r["id"]:r for r in json.loads((OUT/"panel.json").read_text())["test"]}
    if any(r.get("release_protocol")=="simultaneous" for r in panel.values()):
        from scripts.v3.evaluate_simultaneous_release import render_examples
        render_examples({r["source_task"]:r for r in panel.values()},
                        [json.loads(line) for line in (OUT/"frozen_pairs.jsonl").read_text().splitlines()])
        sys.exit(0)
    records=[json.loads(line) for name in ("classical","test") for line in (OUT/(name+".jsonl")).read_text().splitlines()]
    for case in CASES:
        _,task,flow,method,seed,_,_=case
        record,=[r for r in records if (r["task"],r["flow"],r["method"],r["seed"],r["team"])==(task,flow,method,seed,"pair")]
        render(case,panel[task],record)
