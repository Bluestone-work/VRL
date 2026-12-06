"""Original diagrams for aerial planning and navigation in a branching lumen."""
from artwork import (INK,MUTED,RULE,BLUE,TEAL,ORANGE,arrow,circle,elem,ellipse,
                     export,import_axes,line,paper,paragraph,path,section,text)


def building(p,x,y,w,d,h):
    roof=[(x,y-h),(x+w,y-h-w*.42),(x+w-d,y-h-w*.42-d*.52),(x-d,y-h-d*.52)]
    def poly(pts,fc):
        path(p,'M'+' L'.join(f'{a:.2f},{b:.2f}' for a,b in pts)+' Z',fc,'#bdcbd1',.38)
    poly([roof[0],roof[1],(x+w,y-w*.42),(x,y)],'#e2e9eb')
    poly([roof[0],roof[3],(x-d,y-d*.52),(x,y)],'#cfdadc')
    poly(roof,'#f3f6f6')
    for level in range(5,int(h)-2,6):
        line(p,x+2,y-level-1,x+w-2,y-w*.42-level+1,'#c0cdd0',.4)


def drone(p,x,y,s,color,tilt=0):
    g=elem(p,'g',transform=f'translate({x} {y}) rotate({tilt}) scale({s})')
    for xx,yy in [(-12,-6),(10,-8),(-10,8),(13,5)]:
        line(g,0,0,xx,yy,INK,2.2)
        ellipse(g,xx,yy,6.9,2.9,'#f7fafb',color,.85)
        line(g,xx-5,yy+1,xx+5,yy-1,color,.8)
        circle(g,xx,yy,1,INK)
    path(g,'M-5,-3 L1,-5 6,-2 4,3 -1,5 -6,2 Z',color,INK,.6)
    path(g,'M-3,-2 L1,-3 3,-2 1,0 Z','#eaf3f5')


def cluster(p,x,y,color,s=1):
    g=elem(p,'g',transform=f'translate({x} {y}) scale({s})')
    for xx,yy,r in [(-3,-.4,1.8),(-1,-2,1.8),(1.7,-2.4,1.45),(3.3,-.4,1.5),
                      (1.8,1.6,1.9),(-1.1,1.5,1.75),(.2,-.2,1.8)]:
        circle(g,xx,yy,r,color,'white',.25)


def hero():
    p=paper(410,'Aerial swarm planning adapted for vascular microrobot navigation')
    section(p,'a','Coordinated flight in open airspace',15)
    section(p,'b','Coordinated passage in a vessel tree',15,267)
    # The airspace is schematic. Roads and roofs establish altitude and scale cues.
    path(p,'M10,125 105,79 231,115 133,164 Z','#f1f5f5')
    for x,y,w,d,h in [(62,103,12,11,15),(83,100,12,9,24),(107,97,11,8,13),
        (29,127,13,8,10),(50,130,10,10,20),(79,129,19,9,12),(112,116,13,10,8),
        (157,112,12,9,24),(185,118,14,9,11),(198,131,10,7,26),
        (99,151,13,12,17),(128,150,17,13,25),(158,139,11,8,12)]:
        building(p,x,y,w,d,h)
    for x,y in [(50,65),(98,72),(147,49)]:
        line(p,x,y+5,x,y+37,'#97aeb4',.5,'1.4 2')
    path(p,'M15,71 C49,66 75,54 96,59 S136,79 171,58 L216,34','none',BLUE,1.35,'4 2.5')
    path(p,'M41,34 C70,39 82,58 98,72 S139,91 161,87 L216,78','none',ORANGE,1.35,'2 2')
    path(p,'M102,35 C117,32 131,39 147,49 S182,70 216,59','none',TEAL,1.1,'6 2')
    drone(p,47,65,.97,BLUE,-9)
    drone(p,96,71,.73,ORANGE,14)
    drone(p,146,48,.8,TEAL,-5)
    for x,y,c in [(216,34,BLUE),(216,78,ORANGE),(216,59,TEAL)]:
        circle(p,x,y,2.25,'white',c,.85)
    line(p,96,79,84,93,MUTED,.55)
    text(p,24,100,'Local separation',5.8)
    text(p,10,167,'Independent thrust',6.2,INK,True)
    text(p,10,177,'Routes share airspace. Each vehicle senses locally.',6.1,MUTED)
    # Parallel reasoning across domains, rendered in the same direction.
    arrow(p,232,91,263,91,MUTED,1.2,5)
    text(p,247,81,'Planning',5.6,MUTED,True,'middle')
    text(p,247,88,'logic',5.6,MUTED,True,'middle')
    # Tapered pale vessel tubes, with a visible open inlet and flow-aligned fibres.
    trunk='M282,120 C311,115 326,105 347,94 S373,87 392,81'
    upper='M379,86 C398,80 403,59 418,51 S447,42 464,28'
    lower='M383,85 C411,82 422,99 444,105 S472,117 496,114'
    side='M416,52 C443,56 458,69 480,65'
    lower2='M442,104 C455,113 458,131 473,143'
    for shade,off in [('#ab7976',0),('#dca7a1',1.4),('#f1c7bd',4.8),('#fae4da',7.0)]:
        for route,width in [(side,11),(lower2,10),(upper,16),(lower,18),(trunk,25)]:
            path(p,route,'none',shade,width-off)
    for d,color,dash in [(trunk,BLUE,'4 2'),(upper,BLUE,'4 2'),(lower,ORANGE,'2 2'),(side,TEAL,'6 2')]:
        path(p,d,'none',color,.95,dash)
    inlet=ellipse(p,282,120,3.8,12.3,'#e4ada3','#ac7b74',.75)
    inlet.set('transform','rotate(-15 282 120)')
    for x,y,c in [(333,101,ORANGE),(378,86,BLUE),(446,60,TEAL)]:
        cluster(p,x,y,c,1.3)
    for x,y in [(464,28),(496,114),(480,65)]:
        circle(p,x,y,3,'white',ORANGE,.9)
        circle(p,x,y,1.1,ORANGE)
    for x,y in [(313,109),(349,96),(408,83),(463,108)]:
        ellipse(p,x,y,1.9,1.1,'#7f6871')
    path(p,'M333,107 L327,130 309,130','none',MUTED,.55)
    text(p,304,140,'Hold',6,ORANGE,True)
    path(p,'M378,79 L369,55 342,55','none',MUTED,.55)
    text(p,316,56,'Pass',6,BLUE,True)
    text(p,269,167,'Shared magnetic actuation',6.2,INK,True)
    text(p,269,177,'Ordered passage at the fork, with a 2 mm spacing threshold.',6.1,MUTED)
    line(p,8,187,502,187)
    section(p,'c','Which planning decisions transfer?',201)
    for x,title in [(21,'Aerial swarm'),(184,'Vascular constraint'),(350,'Adapted decision')]:
        text(p,x,217,title,6.5,INK,True)
    for i,(aa,bb,cc) in enumerate([
        ('Fleet size and launch sites','Catheter-accessible lumen','Choose cluster count and releases'),
        ('Waypoint allocation','Tree-constrained routes and flow','Assign targets by geodesic cost'),
        ('Conflict-free passage','Shared branches and wall contact','Temporal plan graph and spacing control')]):
        y=233+i*15
        if i%2==0:
            elem(p,'rect',x=10,y=y-9,width=490,height=14,fill='#f1f5f5')
        for x,v in [(21,aa),(184,bb),(350,cc)]:
            text(p,x,y,v,6.05)
    line(p,8,277,502,277)
    section(p,'d','Frozen coronary task',293)
    import_axes(p,1,3,12,301,137,103,drop_text=True)
    text(p,151,313,'3 clusters',6.4,BLUE,True)
    text(p,151,325,'5 targets',6.4,INK,True)
    paragraph(p,151,344,['Square  catheter root','Triangles  release sites','Orange dots  targets'],5.9)
    text(p,151,383,'Scale bar, 10 mm',5.8,MUTED)
    section(p,'e','Image-guided execution',293,268)
    for i,(title,desc) in enumerate([
       ('Sense','Delayed XY and XZ views, drift and debris'),
       ('Propose','Continuous PPO displacement, up to 1.10 mm'),
       ('Authorize and execute','Pass or hold, wall and spacing projection, 0.1 s servo')]):
        y=315+i*26
        circle(p,278,y-2,2.3,[BLUE,TEAL,ORANGE][i])
        if i<2: arrow(p,278,y+2,278,y+18,RULE,.7,2.8)
        text(p,288,y,title,6.4,INK,True)
        text(p,288,y+9,desc,5.75,MUTED)
    path(p,'M278,373 V389 H268 V313 H274','none',TEAL,.7,'2 2')
    arrow(p,272,313,275,313,TEAL)
    text(p,288,391,'Image update every 0.5 s',6.0,TEAL)
    export(p,'fig1')
