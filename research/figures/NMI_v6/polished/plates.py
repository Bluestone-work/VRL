"""Regenerate the six submission-size plates with python plates.py."""
from io import BytesIO
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from lxml import etree as ET
from artwork import (DATA,HERE,INK,MUTED,RULE,BLUE,TEAL,ORANGE,GOLD,arrow,circle,
                     elem,ellipse,export,import_axes,line,paper,paragraph,path,section,text)
from overview import hero,cluster

mpl.rcParams.update({'font.family':'Liberation Sans','font.size':6,'axes.labelsize':6,
    'xtick.labelsize':5.5,'ytick.labelsize':5.5,'axes.linewidth':.55,
    'axes.edgecolor':MUTED,'axes.labelcolor':INK,'text.color':INK,
    'xtick.color':MUTED,'ytick.color':MUTED,'xtick.major.width':.5,
    'ytick.major.width':.5,'xtick.major.size':2,'ytick.major.size':2,
    'xtick.major.pad':2,'ytick.major.pad':2,'svg.fonttype':'none',
    'axes.spines.right':False,'axes.spines.top':False,'lines.linewidth':1})


def rows(name):
    with (DATA/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def values(data,key):
    return np.array([float(r[key]) for r in data])


def chart(parent,x,y,w,h,margins,draw):
    """Axes margins are physical points, independent of panel dimensions."""
    l,t,r,b=margins
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([l/w,b/h,1-(l+r)/w,1-(t+b)/h])
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6e8',lw=.4)
    draw(ax)
    stream=BytesIO()
    uid='plot'+str(len(parent))
    with mpl.rc_context({'svg.hashsalt':uid}):
        fig.savefig(stream,format='svg',transparent=True,metadata={'Date':None})
    plt.close(fig)
    grp=elem(parent,'g',transform=f'translate({x} {y})')
    svg=ET.fromstring(stream.getvalue())
    for n in svg.iter():
        for key,val in list(n.attrib.items()):
            if key=='id': n.set(key,uid+val)
            elif key.endswith('href') and val.startswith('#'): n.set(key,'#'+uid+val[1:])
            elif 'url(#' in val: n.set(key,val.replace('url(#','url(#'+uid))
    for child in list(svg):
        if ET.QName(child).localname in ('g','defs'): grp.append(child)


def key(p,x,y,label,col,style=None):
    line(p,x,y-1.7,x+10,y-1.7,col,1.3,style)
    text(p,x+13,y,label,5.8,MUTED)


def intervals(ax,data,mean,lo,hi,scale=1,colors=None):
    for i,row in enumerate(data):
        v,l,h=[float(row[k])*scale for k in (mean,lo,hi)]
        ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',ms=3.4,capsize=1.8,
                    lw=1.0,color=(colors or [BLUE]*len(data))[i])
    ax.invert_yaxis()


def fig2():
    p=paper(360,'Perception, action selection and training of the local controller')
    section(p,'a','From two image planes to a bounded 3D action',15)
    for x,title in [(12,'Observe'),(144,'Encode'),(277,'Predict and score'),(405,'Act')]:
        text(p,x,35,title,6.8,INK,True)
    for x1,x2 in [(92,132),(220,265),(359,394)]: arrow(p,x1,61,x2,61,MUTED,1)
    for j in range(3):
        x=15+j*3;y=47+j*3
        path(p,f'M{x},{y} l35,0 0,22 -35,0 Z','#f6fafb',BLUE,.65)
    path(p,'M23,69 Q36,68 41,62 L53,57 M41,62 L55,66','none',BLUE,2)
    for j in range(3):
        x=152+j*9;y=47+j*2
        path(p,f'M{x},{y} l12,-4 0,29 -12,4 Z',['#d6e7ef','#aacddc',BLUE][j],BLUE,.6)
    for xx,yy in [(190,51),(196,65),(205,54),(199,58),(189,65)]:
        circle(p,xx,yy,2,TEAL)
    for j in range(8):
        angle=(j-3.5)*.28
        arrow(p,288,61,288+31*np.cos(angle),61+20*np.sin(angle),TEAL if j==2 else '#b4c8c8',1.5 if j==2 else .55)
    for dx,dy in [(21,0),(-8,-12),(-6,11)]:arrow(p,418,65,418+dx,65+dy,MUTED,.6)
    arrow(p,418,65,438,48,ORANGE,1.5)
    details=[(12,['Biplane masks and rays','Drift, target and debris tracks']),
             (144,['Multi-scale visual CNN','Ego-relational PointNet']),
             (277,['Frozen dynamics ensemble','8 continuous proposals']),
             (405,['Selected displacement','Bound of 1.10 mm'])]
    for x,v in details:paragraph(p,x,89,v,6)
    line(p,12,111,498,111,RULE,.55,'2 2')
    text(p,12,123,'Training only',6.3,INK,True)
    text(p,78,123,'Behaviour cloning and DAgger initialization, then anchored PPO with a separate value network.',6)
    line(p,8,137,502,137)
    section(p,'b','Validation across training seeds',153)
    section(p,'c','Representation and training stage',153,258)
    data=rows('fig2b_validation_curves')
    def curves(ax):
        for s in sorted({r['series'] for r in data}):
            rr=[r for r in data if r['series']==s]
            ax.plot(values(rr,'decisions_k'),values(rr,'val96_safe_pct'),
                    color=TEAL if s.startswith('axial') else BLUE,
                    ls='--' if s.startswith('axial') else '-',lw=.85,marker='o',ms=1.75)
        ax.set(xlim=(-4,310),ylim=(48,63),yticks=[50,54,58,62],
               xlabel='Training decisions (thousands)',ylabel='Safe success (%)')
    chart(p,7,171,237,106,(29,3,5,25),curves)
    key(p,40,166,'Standard',BLUE)
    key(p,100,166,'Axial-core',TEAL,'3 2')
    data_c=rows('fig2c_ablation')
    def ablation(ax):
        for i,r in enumerate(data_c):
            v=float(r['safe_48_pct'])
            ax.plot([25,v],[i,i],color=RULE,lw=1.2)
            ax.plot(v,i,'o',ms=3.8,color=TEAL if i==5 else BLUE)
            if r['seed_values']:
                vals=[float(v) for v in r['seed_values'].split(';')]
                ax.scatter(vals,[i-.21]*len(vals),s=6,facecolors='white',edgecolors=MUTED,lw=.5)
        ax.set(yticks=range(len(data_c)),yticklabels=[r['model'] for r in data_c],xlim=(25,64),
               xlabel='Safe success at 48 obstacles (%)',ylim=(5.6,-.65))
        ax.grid(False);ax.grid(axis='x',color=RULE,lw=.4)
    chart(p,254,161,248,118,(65,6,6,26),ablation)
    line(p,8,282,502,282)
    section(p,'d','Predictive uncertainty on held-out data',299)
    data_d=rows('fig2c_predictor')
    for x,lab in [(23,'Estimator'),(192,'RMSE (mm)'),(302,'Mean σ (mm)'),(418,'2σ coverage')]:
        text(p,x,314,lab,6.1,INK,True)
    for i,(row,name) in enumerate(zip(data_d,['Online least squares','Ensemble spread','Ensemble NLL variance'])):
        y=327+12*i
        for x,v in [(23,name),(192,f"{float(row['rmse_mm']):.3f}"),(302,f"{float(row['sigma_mean_mm']):.3f}" if row['sigma_mean_mm'] else '—'),
                    (418,f"{100*float(row['coverage_2sigma']):.1f}%")]:
            text(p,x,y,v,6.1,TEAL if i==2 else MUTED,i==2)
    export(p,'fig2')


def fig3():
    p=paper(450,'Vascular anatomy and navigation outcomes')
    section(p,'a','Representative vessel trees',15)
    for i,name in enumerate(['Cerebral MCA','Coronary LM','ICA siphon','Renal artery','Femoropopliteal']):
        x=10+99*i
        import_axes(p,3,i+2,x,23,94,62)
        text(p,x+47,98,name,6.3,INK,False,'middle')
    line(p,8,109,502,109)
    section(p,'b','Safe navigation across anatomical classes',124)
    data=rows('fig3b_anatomy')
    xx=[114+i*24 for i in range(10)]+[363+i*24 for i in range(6)]
    text(p,114,143,'Training classes  ·  72 tasks',6.2,BLUE,True)
    text(p,363,143,'Held-out classes  ·  40 tasks',6.2,TEAL,True)
    for i,(x,r) in enumerate(zip(xx,data)):
        text(p,x+10,157,r['col'],5.6,INK,True,'middle')
        for j,k in enumerate(['safe_success','target_coverage','contact_robot_s']):
            v=float(r[k]); y=161+j*18
            weight=min(v/40 if j==2 else v,1)
            rgb=mpl.colors.to_rgb(ORANGE if j==2 else (BLUE if i<10 else TEAL))
            bg=mpl.colors.to_hex([1-(1-a)*weight*.76 for a in rgb])
            elem(p,'rect',x=x,y=y,width=21,height=15,fill=bg,
                 stroke=INK if r['col']=='Mean' else 'none',stroke_width=.55)
            text(p,x+10.5,y+10,f'{v:.1f}' if j==2 else f'{v*100:.1f}'.removesuffix('.0'),5.55,
                 'white' if weight>.86 and j!=2 else INK,False,'middle')
    for j,name in enumerate(['Safe success (%)','Target coverage (%)','Contact (robot·s)']):
        text(p,15,171+18*j,name,6.2)
    text(p,15,228,'Eight tasks per class. The outlined columns show group means.',6,MUTED)
    line(p,8,239,502,239)
    section(p,'c','Executed trajectories in three frozen test episodes',255)
    cases=rows('fig3c_cases')
    for i,(r,name,anatomy,c) in enumerate(zip(cases,['Safe arrival','Arrival with contact','Timeout'],
                 ['Superior mesenteric artery','Multifocal portal tree','Internal carotid siphon'],[TEAL,ORANGE,INK])):
        x=10+166*i
        text(p,x,273,name,6.7,c,True)
        text(p,x,284,anatomy,6,MUTED)
        import_axes(p,3,7+i*2,x,290,148,69,drop_text=True)
        text(p,x,374,f"{r['targets_got']}/{r['targets']} targets   ·   {float(r['T_last_s']):.0f} s",6.3,INK,True)
        text(p,x,385,f"Wall contact   {float(r['wall_contact']):.1f} robot·s",6.1,MUTED)
        # The original vector trace and its shaded contact intervals share the same axes.
        plot_x,plot_y=x+12,405
        text(p,x,397,'Wall clearance (mm)',5.5,MUTED)
        pw,ph=132,31.72
        import_axes(p,3,8+i*2,plot_x,plot_y,pw,ph,data_only=True)
        line(p,plot_x,plot_y,plot_x,plot_y+ph,MUTED,.45)
        line(p,plot_x,plot_y+ph,plot_x+pw,plot_y+ph,MUTED,.45)
        text(p,plot_x-2,plot_y+5,'1.5',5.2,MUTED,False,'end')
        text(p,plot_x-2,plot_y+ph,'0',5.2,MUTED,False,'end')
        text(p,plot_x,plot_y+ph+9,'0',5.2,MUTED)
        text(p,plot_x+pw,plot_y+ph+9,'300 s' if i==2 else '90 s',5.2,MUTED,False,'end')
        text(p,plot_x+pw/2,plot_y+ph+9,'Replay time',5.2,MUTED,False,'middle')
    export(p,'fig3')


def fig4():
    p=paper(419,'Flow perturbations and obstacle encounters')
    section(p,'a','Matched carotid replay under three flow conditions',15)
    for i,r in enumerate(rows('fig4a_flow_replay')):
        x=10+i*166
        import_axes(p,4,2+i*2,x,24,80,57)
        text(p,x+83,35,r['flow_mode'].capitalize(),6.4,INK,True)
        text(p,x+83,48,f"{float(r['inlet_mm_s']):g} mm/s",6,MUTED)
        text(p,x+83,61,'Safe arrival' if r['safe_success']=='True' else 'Timeout',6,
             TEAL if r['safe_success']=='True' else ORANGE,True)
        text(p,x+83,73,f"{float(r['T_last_s']):.1f} s",6)
    line(p,8,88,502,88)
    section(p,'b','Closest approach in a three-cluster replay',104)
    trace=rows('fig4b_trace')
    t=values(trace,'t_s');d=values(trace,'min_pair_mm')
    peak=int(np.nanargmin(d))
    for i,name in enumerate(['Approach','Closest approach','Recovery']):
        k=np.argmin(abs(t-(t[peak]+8*(i-1))))
        x=10+i*166
        import_axes(p,4,8+i,x,112,78,44)
        text(p,x+81,128,name,6.2,INK,True)
        text(p,x+81,140,f"{t[k]:.1f} s   ·   {d[k]:.2f} mm",5.9)
    def spacing(ax):
        ax.plot(t,d,color=BLUE,lw=1)
        ax.axhline(2,color=ORANGE,ls='--',lw=.75)
        ax.plot(t[peak],d[peak],'o',ms=3,color=ORANGE)
        ax.set(xlim=(38,68),ylim=(0,22),yticks=[0,10,20],ylabel='Spacing (mm)')
        ax.tick_params(labelbottom=False)
    def speed(ax):
        for i,c in enumerate([BLUE,ORANGE,TEAL]):
            ax.plot(t,values(trace,'speed_c'+str(i)),color=c,ls=['-','--',':'][i],lw=.85)
        ax.set(xlim=(38,68),ylim=(-.04,1.3),yticks=[0,.5,1],xlabel='Replay time (s)',ylabel='Speed (mm/s)')
    chart(p,10,166,330,35,(39,2,5,3),spacing)
    chart(p,10,204,330,57,(39,1,5,24),speed)
    key(p,351,175,'Minimum pair spacing',BLUE)
    key(p,351,189,'2 mm simulation threshold',ORANGE,'3 2')
    for i,c in enumerate([BLUE,ORANGE,TEAL]):
        key(p,351,208+i*12,f'Cluster {i+1} speed',c,[None,'3 2','1 2'][i])
    line(p,8,264,502,264)
    section(p,'c','Safe arrival under obstacle load',280)
    section(p,'d','Causes of unsuccessful arrival',280,258)
    data=rows('fig4cd_axial_robustness')
    labels=['Pure pursuit','QR + PPO','Residual PPO','Base + rule','CNN-PPO']
    def success(ax):
        for i,(count,c,m) in enumerate([('28',BLUE,'o'),('48',TEAL,'s')]):
            rr=[r for r in data if r['obstacles']==count and r['type']=='safe_success']
            v=values(rr,'val1')
            ax.errorbar(v,np.arange(5)+(i-.5)*.28,xerr=[v-values(rr,'val2'),values(rr,'val3')-v],
                        color=c,fmt=m,capsize=1.5,lw=.7,ms=2.8)
        ax.set(xlim=(-2,72),yticks=range(5),yticklabels=labels,ylim=(4.5,-.5),xlabel='Safe arrival (%)')
        ax.grid(False);ax.grid(axis='x',color=RULE,lw=.4)
    chart(p,6,301,242,109,(59,3,4,23),success)
    text(p,64,295,'●  28 particles',5.8,BLUE)
    text(p,122,295,'■  48 particles',5.8,TEAL)
    def fails(ax):
        for j,count in enumerate(['28','48']):
            rr=[r for r in data if r['obstacles']==count and r['type']=='failure_breakdown']
            xx=np.arange(5)+j*6;bottom=np.zeros(5)
            for key_,c in zip(['val1','val2','val3'],[ORANGE,GOLD,'#9eacb2']):
                v=values(rr,key_);ax.bar(xx,v,.72,bottom=bottom,color=c);bottom+=v
        ax.set(ylim=(0,103),yticks=[0,50,100],ylabel='Routes (%)',xticks=list(range(5))+list(range(6,11)),
               xticklabels=['PP','QR','Res','Rule','CNN']*2)
    chart(p,257,303,244,89,(32,2,4,14),fails)
    key(p,287,295,'Particle',ORANGE);key(p,341,295,'Wall',GOLD);key(p,389,295,'Timeout / lost','#9eacb2')
    text(p,337,405,'28 particles',6,INK,True,'middle')
    text(p,451,405,'48 particles',6,INK,True,'middle')
    export(p,'fig4')


def fig5():
    p=paper(410,'Release configuration, cluster count and coordinated passage')
    section(p,'a','Changing cluster count on the same four-target task',15)
    for i,r in enumerate(rows('fig5a_n_replay')):
        x=10+i*166
        import_axes(p,5,i+2,x,27,80,61)
        text(p,x+82,36,f"{i+1} cluster"+('' if i==0 else 's'),6.6,INK,True)
        text(p,x+82,49,f"{round(float(r['target_coverage'])*4)}/4 targets",6.2)
        text(p,x+82,61,f"{float(r['T_last_s']):.1f} s",6.2)
        text(p,x+82,73,f"{float(r['wall_contact']):.1f} robot·s",5.9,MUTED)
    text(p,12,100,'Time is scored at the 300 s deadline. Wall contact occurred in all three replays.',6.1,MUTED)
    line(p,8,111,502,111)
    section(p,'b','Passage authorization and safety interventions',127)
    section(p,'c','Performance by planner-selected cluster count',127,254)
    key(p,12,143,'Wait / hold','#9aa5ae')
    key(p,80,143,'Pass','#0072b2')
    key(p,130,143,'Spacing rewrite','#d55e00')
    key(p,12,155,'Wall projection',INK)
    text(p,94,155,'Dashed line, closest approach',5.7,MUTED)
    tx,ty,tw,th=27,164,209,71.13
    import_axes(p,5,5,tx,ty,tw,th,data_only=True)
    for i in range(3):
        text(p,tx-4,ty+(i+.70)*th/3.25+2,f'C{i+1}',5.7,INK,False,'end')
    duration=float(rows('fig4b_trace')[-1]['t_s'])
    for tick in [0,50,100,150,200]:
        px=tx+tw*tick/duration
        text(p,px,ty+th+7,str(tick),5.4,MUTED,False,'middle')
    text(p,tx+tw/2,ty+th+18,'Replay time (s)',6,MUTED,False,'middle')
    text(p,13,266,'Wall projection and spacing rewrites can coincide with passage.',5.8,MUTED)
    grp=rows('fig5c_by_n')
    for j,(mean,lo,hi,scale,title,xlim) in enumerate([
        ('coverage','cov_lo','cov_hi',100,'Coverage (%)',(60,101)),
        ('T_last','T_lo','T_hi',1,'Last arrival (s)',(60,265))]):
        def panel(ax):
            intervals(ax,grp,mean,lo,hi,scale)
            ax.set(xlim=xlim,yticks=range(4),yticklabels=[f"N = {r['n']} ({r['tasks']})" for r in grp] if j==0 else [],
                   xlabel=title)
        chart(p,252+j*143,149,144 if j==0 else 111,102,(49 if j==0 else 8,5,6,24),panel)
    text(p,260,259,'Parentheses give task counts. Whiskers show 95% CIs.',5.8,MUTED)
    line(p,8,279,502,279)
    section(p,'d','Release and scheduling ablations on the frozen test set',296)
    data=rows('fig5d_ablation')
    def abl(ax):
        intervals(ax,data,'safe_success_pct','ci_lo','ci_hi')
        ax.scatter(values(data,'conflict_pct'),range(4),marker='D',s=10,color=ORANGE)
        ax.set(xlim=(-2,85),yticks=range(4),yticklabels=['Shared root','Root + TPG and headway','Joint release, no TPG','Full method'],xlabel='Tasks (%)')
        ax.grid(False);ax.grid(axis='x',color=RULE,lw=.4)
    chart(p,9,312,324,96,(90,3,8,24),abl)
    text(p,350,327,'●  Safe success (95% CI)',6.1,BLUE)
    text(p,350,342,'◆  Conflict-task rate',6.1,ORANGE)
    paragraph(p,350,367,['Shared-root spacing violation','fell from 1.69 to 1.06 pair·s','with TPG and headway.'],6)
    export(p,'fig5')


def fig6():
    p=paper(335,'Planned benchtop validation and simulation reference')
    section(p,'a','Proposed perfusion and imaging platform',15)
    # Signal path and tubing are positioned behind the hardware.
    path(p,'M67,86 H108 C117,86 112,105 129,105 H192','none',BLUE,2)
    path(p,'M257,51 H359 V62','none',TEAL,.8)
    arrow(p,359,56,359,62,TEAL)
    path(p,'M382,81 H419 V100','none',ORANGE,.8)
    arrow(p,419,94,419,100,ORANGE)
    path(p,'M417,123 V132 H288 V110','none',ORANGE,.8)
    arrow(p,288,116,288,110,ORANGE)
    # Pump with plunger, barrel, ticks and base.
    path(p,'M21,97 l58,0 10,-7 -58,0 Z','#e1e9e9',MUTED,.7)
    path(p,'M21,97 h58 v10 h-58 Z','#d4dfe1',MUTED,.7)
    elem(p,'rect',x=32,y=78,width=35,height=12,rx=2,fill='#e6f2f4',stroke=BLUE,stroke_width=.9)
    for x in range(37,64,5):line(p,x,79,x,83,BLUE,.5)
    line(p,16,84,34,84,MUTED,1.6);line(p,16,80,16,88,MUTED,1.6)
    path(p,'M67,81 L72,84 67,87 Z',BLUE)
    text(p,18,124,'Perfusion pump',6.2,INK,True)
    text(p,18,135,'0.025–0.10 mm/s',5.85,MUTED)
    elem(p,'rect',x=104,y=83,width=11,height=8,fill='white',stroke=BLUE,stroke_width=.8)
    line(p,109,82,113,66,MUTED,.55);text(p,92,61,'Flow sensor',6)
    # Platform and Y channel in a transparent block inside the coil workspace.
    path(p,'M159,114 l86,18 65,-28 -84,-16 Z','#e0e7e8','#9eb0b5',.75)
    path(p,'M159,114 v7 l87,18 v-7 Z','#cbd7da','#9eb0b5',.75)
    path(p,'M246,132 l64,-28 v7 l-64,28 Z','#d7e1e2','#9eb0b5',.75)
    for x,y,angle in [(193,91,-20),(278,98,-20)]:
        coil=elem(p,'g',transform=f'translate({x} {y}) rotate({angle})')
        for dx in range(-4,5,2):ellipse(coil,dx,0,9,16,'none','#b77842',1.05)
    path(p,'M198,103 l42,-12 27,8 -42,13 Z','#e5f3f4',BLUE,.75)
    path(p,'M203,103 l24,-5 16,0 M227,98 l9,-5','none',BLUE,1.25)
    cluster(p,220,100,TEAL,.55)
    # The optical objective and field of view.
    path(p,'M230,62 l-14,32 35,1 -12,-33 Z','#eef5f5')
    elem(p,'rect',x=222,y=40,width=29,height=15,rx=1,fill='#d5e0e2',stroke=MUTED,stroke_width=.8)
    path(p,'M227,55 h17 l-3,9 h-11 Z','#94a7ad',MUTED,.75)
    text(p,183,33,'Optical camera, ≥10 fps',6.2,INK,True)
    text(p,168,153,'Coil array and transparent PDMS bifurcation',6.2,INK,True)
    # Monitor and amplifier rack.
    elem(p,'rect',x=337,y=63,width=43,height=25,rx=1.5,fill='#d8e4e5',stroke=MUTED,stroke_width=1)
    elem(p,'rect',x=340,y=66,width=37,height=18,fill='#f8fbfb',stroke=MUTED,stroke_width=.4)
    path(p,'M342,79 q12,-1 17,-7 l13,-2 M357,75 l13,5','none',TEAL,1.2)
    line(p,357,89,357,94,MUTED,2);line(p,350,95,365,95,MUTED,1.6)
    text(p,324,47,'Control workstation',6.2,INK,True)
    for i in range(3):
        elem(p,'rect',x=401,y=101+7*i,width=42,height=6,fill='#f3e7db',stroke='#927251',stroke_width=.6)
        circle(p,407,104+7*i,1.1,ORANGE)
        line(p,414,104+7*i,435,104+7*i,'#aa8969',.6)
    text(p,385,147,'Current amplifiers',6.2,INK,True)
    line(p,8,166,502,166)
    section(p,'b','Simulation reference',181)
    section(p,'c','Planned physical measurements',181,270)
    data=rows('fig6d_sim_preregistered')
    def control(ax):
        intervals(ax,data,'sim_safe_pct','sim_ci_lo','sim_ci_hi',colors=[BLUE,BLUE,BLUE,TEAL])
        ax.set(xlim=(30,92),yticks=range(4),yticklabels=[f"{r['regime']} ({r['sim_n']})" for r in data],
               xlabel='Simulated safe success (%)')
        ax.grid(False);ax.grid(axis='x',color=RULE,lw=.4)
    chart(p,8,197,238,98,(55,4,6,24),control)
    text(p,16,311,'Points show task means and whiskers show 95% bootstrap CIs.',5.8,MUTED)
    text(p,16,322,'Parentheses give the number of simulation tasks.',5.8,MUTED)
    for i,(title,desc) in enumerate([
        ('Calibrate actuation','Measure coil degrees of freedom and independent channels.'),
        ('Measure interference','Sweep pair spacing from 0.5 to 6 mm.'),
        ('Check catheter access','Verify accessible lumen and release timing.'),
        ('Acquire microscopy','Record approach, bifurcation passage and arrival.'),
    ]):
        y=203+24*i
        text(p,282,y,title,6.3,INK,True)
        text(p,282,y+9,desc,5.8,MUTED)
    text(p,282,308,'In vitro acquisition pending',6.4,ORANGE,True)
    text(p,282,320,'≥10 planned repeats per flow regime, 1–3 clusters.',5.9,MUTED)
    export(p,'fig6')


if __name__=='__main__':
    for build in (hero,fig2,fig3,fig4,fig5,fig6):
        build()
    import fitz
    with fitz.open() as collection:
        for index in range(1,7):
            with fitz.open(HERE/f'fig{index}.pdf') as plate:
                collection.insert_pdf(plate)
        collection.set_toc([[1,f'Figure {i}',i] for i in range(1,7)])
        collection.save(HERE/'navigation-figures.pdf',garbage=3,deflate=True)
