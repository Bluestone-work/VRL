"""Per-view direction glyphs for the full-route camera replay."""
import numpy as np
from PIL import ImageDraw
from scripts.v3.render_full_failures import label, INK, MUTED

FLOW='#2bab66'
COMMAND='#5597ff'
CHOSEN='#ea7630'


def arrow(draw,origin,delta,color,width=2):
    length=np.linalg.norm(delta)
    x,y=origin
    if length<1.6:
        draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
        return
    delta=np.asarray(delta)
    tip=np.asarray(origin)+delta
    unit=delta/length
    base=tip-unit*min(5.,length*.55)
    wing=np.array([-unit[1],unit[0]])*min(3.,length*.32)
    draw.line([origin,tuple(tip)],fill=color,width=width)
    draw.polygon([tuple(tip),tuple(base+wing),tuple(base-wing)],fill=color)


def projected(vector,axes):
    return vector[list(axes)]*[1.,-1.]


def motion_legend(tile,axes,flow,command):
    d=ImageDraw.Draw(tile)
    d.rectangle((114,113,159,159),fill='#112334')
    origin=(137,136)
    d.line((118,136,156,136),fill='#465767')
    d.line((137,117,137,155),fill='#465767')
    for vec,color in ((command,COMMAND),(flow,FLOW)):
        speed=np.linalg.norm(vec)
        if speed>1e-10:
            arrow(d,origin,projected(vec/speed,axes)*19,color)


def action_grid(draw,x,y,moves,action,axes):
    for a in range(12):
        cx=x+(a%4)*50
        cy=y+(a//4)*42
        selected=(a==action)
        draw.rounded_rectangle((cx,cy,cx+47,cy+39),radius=4,fill='#ffead8' if selected else 'white',
                               outline=CHOSEN if selected else '#d4dde1')
        label(draw,cx+2,cy,str(a),10,INK if selected else MUTED,bold=True)
        if moves is not None:
            arrow(draw,(cx+23,cy+22),projected(moves[a],axes)*23,CHOSEN if selected else '#577186')
