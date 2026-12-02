"""Render the twenty archived failure trajectories with their time-matched camera exposures."""
import base64
import csv
import gzip
import json
import sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, GifImagePlugin

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from replay import ROOT, exp
with gzip.open(OUT.parent/'replays.json.gz','rt') as fp: CASES=json.load(fp)
with (OUT.parent/'逐例结果.csv').open(encoding='utf-8-sig') as fp: ROWS=list(csv.DictReader(fp))
BG,INK,MUTED,PANEL,GRID,BLUE,AMBER,CYAN,RED,GREEN,WHITE='#f2f4f2','#192b32','#52656b','#ffffff','#c1cbcb','#1c6387','#ffb43f','#61d9fb','#b53a29','#237652','#ffffff'
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-'
@lru_cache(None)
def font(n,b=False):return ImageFont.truetype(FONT+('Bold' if b else 'Regular')+'.ttc',n,index=2)
def txt(d,xy,s,n=16,fill=INK,b=False):d.text(xy,s,font=font(n,b),fill=fill,anchor='lt')
def circ(d,x,y,r,color,width=2):d.ellipse((x-r,y-r,x+r,y+r),outline=color,width=width)
def line(d,points,color,width=2):
    if len(points)>1:d.line(list(map(tuple,points)),fill=color,width=width)
def project(points,box,route,axes):
    ox,oy,w,h=box
    lo=route[:,axes].min(0);hi=route[:,axes].max(0)
    s=min((w-20)/max(.4,hi[0]-lo[0]),(h-16)/max(.4,hi[1]-lo[1]))
    return ((points[:,axes]-(lo+hi)/2)*[s,-s]+[ox+w/2,oy+h/2]).round().astype(int)
def palette():
    colors=[BG,INK,MUTED,PANEL,GRID,BLUE,AMBER,CYAN,RED,GREEN,WHITE]+['#%02x%02x%02x'%(v,v,v) for v in range(0,256,8)]
    from PIL import ImageColor
    p=Image.new('P',(1,1)); p.putpalette([c for item in colors for c in ImageColor.getrgb(item)]+[0]*(768-len(colors)*3))
    return p
PAL=palette()
S=204
def render(num):
    c,r=CASES[num-1],ROWS[num-1]; ref=c['ref']; arm=c['arm']; idx=ref['index']
    row,team,flow=exp.nav.random_route(idx,'test');i=int(team[-1])
    folder=ROOT/f'forks_dqn_{arm}'; net=exp.load_net(arm,str(folder/f"{arm}_forks_{c['epoch']}.pt"))
    sensor=exp.NextStageInputs() if arm in exp.LOOKAHEAD_ARMS else exp.DirectWaypointInputs()
    steps=c['steps'];dec=c['frames'];elapsed=c['elapsed']
    positions=np.array([c['start']]+[s['p'] for s in steps]);route=np.array(c['route'])
    remain=np.array([c['length']]+[s['remain'] for s in steps]); times=np.array([0]+[s['t'] for s in steps])
    whole=np.vstack([route,positions])
    base=Image.new('RGB',(920,555),BG);draw=ImageDraw.Draw(base)
    txt(draw,(20,14),f"{num:02d}   {r['血管']}  /  {r['终止']}",24,b=True)
    txt(draw,(20,47),f"{r['模型']}    ·    路线 {idx}    ·    {r['血流']}流    ·    节点 {ref['start']} → {ref['target']}",16,MUTED)
    edges=[(474,101,203,204),(693,101,203,204)]; maps=[]
    for j,axes in enumerate(((0,1),(0,2))):
        x=20+j*221
        txt(draw,(x,77),'双目 '+('XY','XZ')[j]+'  /  3.2 mm',15,b=True)
        ox,oy,w,h=edges[j]; draw.rectangle((ox,oy,ox+w,oy+h),fill=PANEL)
        txt(draw,(ox,77),'路线 '+('XY','XZ')[j]+'  /  仿真',15,b=True)
        map_route=project(route,edges[j],whole,axes);map_pos=project(positions,edges[j],whole,axes)
        line(draw,map_route,GRID,2)
        for node in c['forks']:
            k=c['nodes'].index(node);circ(draw,*map_route[k],3,MUTED,1)
        circ(draw,*map_route[-1],5,GREEN)
        maps.append(map_pos)
    txt(draw,(20,317),'蓝圈  候选点     橙圈  当前选点     白十字  团定位',14,MUTED)
    txt(draw,(474,317),'灰线  计划路线     蓝线  实际轨迹     绿圈  终点',14,MUTED)
    txt(draw,(20,388),'沿血管到终点的剩余距离（mm）',15,b=True)
    x0,y0,x1,y1=24,421,895,491; draw.rectangle((x0,y0,x1,y1),fill=PANEL)
    mx=max(1.,remain.max())*1.08
    plot=np.column_stack([x0+(x1-x0)*times/elapsed,y1-(y1-y0)*remain/mx]).round().astype(int)
    txt(draw,(20,510),'0 s',13,MUTED);txt(draw,(810,510),f'{elapsed:.2f} s',13,MUTED)
    name=f"{num:02d}_{idx}.gif";path=OUT/name
    offsets=[];dur=[]; display=[];nd=0;ns=0; last=None
    def decision(t,k,h,a,stage):
        nonlocal nd
        assert np.isclose(t,dec[nd]['t'],atol=1.e-5) and a==dec[nd]['a'] and stage==dec[nd]['stage']
        nd+=1
    def physics(env,info,geo,vel):
        nonlocal ns
        ns+=1
        assert np.allclose(env.positions_mm[i],positions[ns],rtol=0,atol=1.e-7) and abs(geo[i]-remain[ns])<1.e-7
    def frame(t,k,raw,final=False):
        view,pos,camtime=raw; item=dec[nd-1];a=item['a']
        im=base.copy();d=ImageDraw.Draw(im)
        world=np.array(item['candidates'])+item['estimate']
        for j,axes in enumerate(((0,1),(0,2))):
            img,origin=view.frames[j];xy=pos[list(axes)]
            # x/y in the source frames are the first/second array dimensions.
            xp=np.arange(81)*.04-1.6
            px=np.rint((xy[:,None]+xp-origin[:,None])/view.pixel).astype(int)
            valid=(px>=0)&(px<img.shape[0])
            patch=img[np.ix_(*px.clip(0,img.shape[0]-1))].T
            grey=np.clip((patch-view.threshold+.09)*950+20,12,245)
            grey[np.logical_not(valid[1][:,None]&valid[0][None,:])]=0
            tex=Image.fromarray(np.flipud(grey).astype(np.uint8)).resize((S,S),Image.Resampling.NEAREST)
            left,top=20+j*221,101
            im.paste(tex,(left,top));loc=Image.new('RGBA',(S,S));dr=ImageDraw.Draw(loc)
            pts=(world[:,axes]-xy)*[(S/3.24),-(S/3.24)]+[(S-1)/2]*2
            for xx,yy in pts:circ(dr,xx,yy,3,CYAN,1)
            xx,yy=pts[a];circ(dr,xx,yy,7,AMBER,3)
            dr.line((96,102,108,102),fill=WHITE,width=1);dr.line((102,96,102,108),fill=WHITE,width=1)
            im.paste(loc,(left,top),loc)
            xy2=maps[j];line(d,xy2[:k+1],BLUE);circ(d,*xy2[k],4,RED if final else BLUE,2)
        act={0:'前进',1:'短进',2:'后退',11:'保持'}.get(a,'方向候选')
        d.rectangle((20,348,896,378),fill=PANEL)
        txt(d,(28,355),f"{t:6.2f} s    动作 {a}  {act}    阶段点 {item['stage']+1}/{len(c['forks'])+1}    剩余 {remain[k]:.3f} mm",17,b=True)
        txt(d,(671,356),f"相机帧 {camtime:.2f} s",15,MUTED)
        line(d,plot[:k+1],BLUE);circ(d,*plot[k],4,RED if final else BLUE)
        if final: txt(d,(270,508),f"终止 · {r['终止']}    {t:.2f} s",18,RED,True)
        return im.quantize(palette=PAL,dither=Image.Dither.NONE)
    with path.open('wb') as out:
        def write(t,k,raw,final=False):
            im=frame(t,k,raw,final)
            if not offsets:out.writelines(GifImagePlugin.getheader(im,info=dict(loop=0,optimize=False))[0])
            offsets.append(out.tell())
            delay=2000 if final else 200 if t>=elapsed-4.0001 else 95
            dur.append(int(round(delay/10))*10);display.append(round(t,4))
            out.writelines(GifImagePlugin.getdata(im,duration=dur[-1],disposal=1))
        def command(t,ep,est,requests,cmd,done):
            nonlocal last
            last=(ep.sensor.acquisitions[est.frame_time_s],est.pos[i].copy(),est.frame_time_s)
            if abs(t-dec[nd-1]['t'])<1.e-5 or t>=elapsed-4.0001:write(t,ns,last)
        result,_,_=exp.nav.episode(row,flow,team,'dqn',12,net,exp.nav.SEED+idx,first_contact_ends=True,
             visual_features=sensor,active_speed_mm_s=1.5,image_guidance='forks',
             candidate_transform=exp.image_guided_moves if arm in exp.IMAGE_ARMS else None,
             on_decision=decision,on_command=command,on_physics=physics)
        assert (result['ending'],ns,nd)==(ref['ending'],len(steps),len(dec)) and result['action_counts'][i]==ref['action_counts']
        write(elapsed,ns,last,True);offsets.append(out.tell());out.write(b';')
    with Image.open(path) as gif:
        assert gif.n_frames==len(dur)>1 and gif.info['loop']==0
        for k in range(gif.n_frames):
            gif.seek(k);gif.load()
    return dict(name=name,title=f"{num:02d}　{r['血管']} · {r['终止']}",note=r['结局证据'],model=r['模型'],offsets=offsets,durations=dur,times=display)

if __name__=='__main__':
    torch.set_num_threads(1)
    with get_context('fork').Pool(6) as pool: items=pool.map(render,range(1,21))
    (OUT/'frames.json').write_text(json.dumps(items,ensure_ascii=False))
    print(sum(len(c['times']) for c in items),'frames',flush=True)
