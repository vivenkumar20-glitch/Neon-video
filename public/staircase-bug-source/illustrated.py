"""The Staircase Bug / illustrated edition. Original inked art, generated with geometry."""
from PIL import Image,ImageDraw,ImageFilter
from functools import lru_cache
from math import sin,cos,pi,hypot,sqrt,atan2
import numpy as np, random, sys, os, subprocess as sp
from pathlib import Path
from render import font,knee,ease,clamp,mix,blend,REG,BOLD,SERIF,MONO
W,H=1280,720
FPS=int(os.environ.get("FPS",24))
INK='#332432'; PAPER='#f7e0aa'; CREAM='#ffe9ba'; CORAL='#d35648'; GOLD='#ffbf53'; MINT='#8ec9a9'; GREEN='#355d60'; PURPLE='#55364e'
ROOT=Path(__file__).parent; OUT=ROOT/'illustrated';OUT.mkdir(exist_ok=True)
def line(d,pts,fill=INK,w=4):
    d.line(pts,fill=fill,width=max(1,int(w)),joint='curve')
def roundc(d,p,r,c,edge=None,w=2):
    x,y=p;d.ellipse((x-r,y-r,x+r,y+r),fill=c,outline=edge,width=w)
def ov(d,box,c,edge=None,w=2):d.ellipse(box,fill=c,outline=edge,width=w)
def shape(d,p,c,edge=INK,w=3):
    d.polygon(p,fill=c)
    if edge:line(d,p+[p[0]],edge,w)
def spline(raw,closed=True):
    ps=raw if closed else [raw[0]]+raw+[raw[-1]]
    ans=[]
    for i in (range(len(ps)) if closed else range(1,len(ps)-2)):
        a,b,c,d=(ps[(i+j)%len(ps)] for j in (-1,0,1,2))
        for n in range(5):
            v=n/5
            ans.append(tuple(.5*((2*b[k])+(-a[k]+c[k])*v+(2*a[k]-5*b[k]+4*c[k]-d[k])*v*v+(-a[k]+3*b[k]-3*c[k]+d[k])*v*v*v) for k in (0,1)))
    if not closed:ans.append(raw[-1])
    return ans
def ink(d,p,c,edge=INK,w=3): shape(d,spline(p),c,edge,w)
def stroke(d,p,c=INK,w=3):line(d,spline(p,False),c,w)
def type_(d,x,y,s,sz=40,c=INK,f=BOLD,anchor='mm',sw=0,sc=INK):
    d.text((x,y),s,font=font(max(9,int(sz)),f),fill=c,anchor=anchor,stroke_width=sw,stroke_fill=sc)
def arrow(d,a,b,c=INK,w=5):
    line(d,[a,b],c,w); angle=atan2(b[1]-a[1],b[0]-a[0]);g=16
    shape(d,[b,(b[0]-g*cos(angle+.46),b[1]-g*sin(angle+.46)),(b[0]-g*cos(angle-.46),b[1]-g*sin(angle-.46))],c,None)
def dash(d,a,b,c=INK,w=3):
    dl=max(1,hypot(b[0]-a[0],b[1]-a[1]))
    for k in range(0,int(dl),23):
        f=k/dl;g=min(1,(k+13)/dl)
        line(d,[(mix(a[0],b[0],f),mix(a[1],b[1],f)),(mix(a[0],b[0],g),mix(a[1],b[1],g))],c,w)
def glyph(d,x,y,s,fc=INK):
    width=d.textlength(s,font=font(23,BOLD))+32
    d.rounded_rectangle((x-width/2,y-19,x+width/2,y+19),radius=11,fill=CREAM,outline=fc,width=2)
    type_(d,x,y-1,s,23,fc)
def pop(d,x,y,s,t,c=GOLD):
    n=max(0,min(1,t))
    for i in range(9):
        a=i*2*pi/9+.38;r=24+31*n
        line(d,[(x+cos(a)*r,y+sin(a)*r),(x+cos(a)*(r+14*(1-n*.4)),y+sin(a)*(r+14*(1-n*.4)))],c,4)
    if s:type_(d,x,y,s,30,c,BOLD,sw=2)
PALETTES=[
('#fbce90','#c27779','#4d444f','#ad665d'),('#e4cf99','#a7ac8e','#465656','#88665d'),
('#f2be81','#bb6b72','#523853','#99615b'),('#d1d9b5','#9bbb92','#3d6267','#628f88'),
('#e2a6a0','#9b658f','#503752','#90606e'),('#f8d99c','#e0a15b','#594331','#c99061'),
('#ffe1ad','#e8b77e','#654354','#ba8881'),('#dcc6d8','#ad7f9e','#553b62','#a07187'),
('#fbe0ae','#cbae7b','#51665d','#9aa779'),('#cdd6bc','#85a8a3','#3d525d','#628686'),
('#ffdb9f','#cf916f','#554455','#a28377'),('#f3b081','#b8798c','#49435e','#9688a8')]
@lru_cache(20)
def sky(pa,variant):
    a,b,deep,mid=PALETTES[pa];yy,xx=np.ogrid[:H,:W]
    r=np.random.default_rng(pa*30+variant)
    A=np.asarray(blend(a,a,0));B=np.asarray(blend(b,b,0))
    amt=np.clip((yy/850)+(xx-W/2)/3000,0,1)
    col=A+(B-A)*amt[:,:,None]+r.normal(0,1.52,(H,W,1))
    return Image.fromarray(np.uint8(np.clip(col,0,255)))
def cloud(d,x,y,s,c):
    ink(d,[(x-94*s,y+11*s),(x-76*s,y-8*s),(x-46*s,y-12*s),(x-25*s,y-38*s),(x+10*s,y-39*s),(x+26*s,y-22*s),(x+63*s,y-28*s),(x+91*s,y-9*s),(x+105*s,y+9*s)],c,None)
def bricks(d,x0,y0,x1,y1,base):
    r=random.Random(int(x0*18+y0*17))
    for j,y in enumerate(range(int(y0)+12,int(y1),23)):
        st=int(x0)+7+(j*21)%37
        for x in range(st,int(x1)-12,43):
            if r.random()<.52:
                n=min(x+r.randrange(12,37),x1-2)
                line(d,[(x,y),(n,y),(n,y+4)],blend(base,INK,.24),1)
def balconies(d,x,y,w,h,b,trim,r):
    d.rectangle((x,y,x+w,y+h),fill=b)
    shape(d,[(x+w,y),(x+w+22,y+16),(x+w+22,y+h),(x+w,y+h)],blend(b,INK,.25),None)
    for yy in range(y+32,y+h-8,73):
        for xx in range(x+12,x+w-22,40):
            col=GOLD if r.random()<.42 else blend(trim,INK,.31)
            d.rounded_rectangle((xx,yy,xx+22,yy+34),radius=6,fill=col,outline=trim,width=2)
            line(d,[(xx+11,yy+2),(xx+11,yy+33)],trim,2)
            line(d,[(xx-3,yy+33),(xx+25,yy+33)],trim,3)
def vines(d,x,y,s,phase=.0,c=GREEN):
    for j in range(6):
        x1=x+sin(j*1.4+phase)*15*s; y1=y-j*20*s
        stroke(d,[(x,y),(mix(x,x1,.5),mix(y,y1,.6)),(x1,y1)],c,2)
        for z in (-1,1):
            k=11+3*sin(j)
            ink(d,[(x1,y1),(x1+z*k*s,y1-3*s),(x1+z*16*s,y1-12*s),(x1+z*5*s,y1-9*s)],c,None)
def detailed_arch(d,x,y,w,h,c,trim):
    d.rounded_rectangle((x,y,x+w,y+h+32),radius=w*.48,fill=trim)
    d.rounded_rectangle((x+6,y+6,x+w-6,y+h+24),radius=w*.43,fill=c)
    d.rectangle((x+6,y+h,x+w-6,y+h+34),fill=c)
    line(d,[(x+w*.5,y+9),(x+w*.5,y+h+31)],trim,3)
    line(d,[(x+7,y+h*.45),(x+w-5,y+h*.45)],trim,3)
@lru_cache(32)
def backdrop(pa,set_id):
    im=sky(pa,set_id).copy();d=ImageDraw.Draw(im)
    a,b,deep,mid=PALETTES[pa];r=random.Random(300+pa*124+set_id)
    if set_id in (0,1,2,3):
        s=1 if set_id in (0,2) else .65
        roundc(d,(960 if set_id%2==0 else 290,170),77,blend(a,GOLD,.57))
        for k in range(5):cloud(d,120+240*k,81+65*r.random(),.61+r.random()*.6,blend(a,b,.35))
        shape(d,[(-50,424),(140,354),(257,394),(383,327),(568,405),(769,348),(955,407),(1158,320),(1320,397),(1320,700),(-50,700)],blend(b,deep,.30),None)
        for j in range(13):
            x=j*108-49; h=r.randint(62,165);y=455-h
            balconies(d,x,y,r.randint(66,104),h,blend(b,deep,.28+j%3*.09),blend(b,deep,.51),r)
        # Individually inked facade foreground.
        if set_id in (0,1,2):
            x=-68 if set_id!=1 else 930;y=88 if set_id!=2 else -32
            fw=430 if set_id!=1 else 440
            shape(d,[(x-5,y),(x+fw,y-12),(x+fw,620),(x-5,620)],mid,deep,5)
            for k in range(6):
                yy=y+48+k*89
                line(d,[(x,yy),(x+fw,yy-9)],blend(mid,deep,.38),5)
                line(d,[(x,yy-4),(x+fw,yy-13)],blend(mid,a,.32),2)
                if k%2==0:detailed_arch(d,x+81,yy+18,73,85,blend(GOLD,a,.45),deep)
                if k%2==0:detailed_arch(d,x+224,yy+18,74,85,blend(deep,mid,.59),deep)
            bricks(d,x,y,x+fw,590,mid)
            box=(x+190,370,x+353,420)
            d.rounded_rectangle(box,radius=5,fill=blend(GREEN,deep,.26),outline=deep,width=4)
            type_(d,(box[0]+box[2])/2,394,'ALTO MARKET',18,CREAM)
            roof=[(x+68,445),(x+330,433),(x+376,472),(x+39,484)]
            shape(d,roof,blend(CORAL,mid,.18),deep,4)
            for k in range(1,8):
                q=k/8
                line(d,[(mix(x+68,x+330,q),mix(445,433,q)),(mix(x+39,x+376,q),mix(484,472,q))],blend(CREAM,CORAL,.29),7)
        shape(d,[(-30,567),(320,552),(687,560),(1100,535),(1320,535),(1320,720),(-30,720)],blend(mid,deep,.45),None)
        for j in range(12):
            p=(j-4)*145
            line(d,[(640+p*.65,565),(640+p*1.7,721)],blend(mid,deep,.64),1)
        for y in (576,603,646,699):line(d,[(0,y),(1280,y-12)],blend(mid,deep,.60),2)
        for x in (103,1113):
            line(d,[(x,569),(x-7,271),(x+16,247),(x+45,247)],deep,8)
            ov(d,(x+30,243,x+69,264),deep);ov(d,(x+34,253,x+65,270),blend(CREAM,GOLD,.59))
    elif set_id==4:   # high-contrast motion stage: cloth and ink, not a dashboard
        for j in range(10):
            xx=j*160-245
            shape(d,[(xx,0),(xx+73,0),(xx+730,720),(xx+652,720)],blend(a,b,.51 if j%2==0 else .61),None)
        ov(d,(230,-190,1050,697),blend(a,CREAM,.34))
        line(d,[(0,584),(1280,584)],deep,3)
    elif set_id==5:   # hand-painted transit hall
        d.rectangle((0,480,W,H),fill=blend(deep,mid,.59))
        for xx in range(-102,W+240,284):
            detailed_arch(d,xx,77,219,390,blend(a,deep,.27),deep)
            for k in range(17):
                p=(xx+r.randint(10,211),r.randint(145,465))
                ov(d,(p[0],p[1],p[0]+9,p[1]+4),blend(a,CREAM,.34))
        for xx in range(-100,W+220,113):line(d,[(640+(xx-640)*.61,480),(xx,720)],mid,2)
        for yy in (502,539,589,663):line(d,[(0,yy),(W,yy)],mid,2)
    elif set_id==6:   # workshop desk with small, separately inked props
        d.rectangle((0,0,W,H),fill=blend(a,mid,.28))
        for k in range(6):line(d,[(0,62+k*85),(W,43+k*85)],blend(a,mid,.48),2)
        shape(d,[(-30,486),(1280,473),(1330,740),(-30,740)],deep,None)
        for j in range(13):
            xx=r.randrange(10,W);yy=r.randrange(489,709)
            stroke(d,[(xx,yy),(xx+20,yy-5),(xx+82,yy+1)],blend(deep,mid,.44),2)
        ov(d,(55,477,255,528),blend(deep,INK,.25))
        shape(d,[(87,372),(165,372),(157,465),(99,469)],CORAL)
        ov(d,(87,361,165,384),CREAM,INK,3)
        for k in range(3):stroke(d,[(120+k*10,350),(110+k*10,325),(141+k*10,304)],blend(a,CREAM,.55),2)
    else:
        for j in range(7):
            ov(d,(18+j*33,-341+j*25,1270-j*33,944-j*42),blend(a,mid,.25-j*.023))
    return im
GRAIN=np.random.default_rng(810).normal(0,1.1,(H,W)).astype(np.float32)
yy,xx=np.ogrid[:H,:W]; VIG=np.maximum(0,((xx-W/2)/(W*.72))**2+((yy-H/2)/(H*.82))**2-.32)*11
def print_finish(im,i,g):
    a=np.array(im,dtype=np.uint8)
    # Restrained paper grain (stationary to avoid compression shimmer).
    delta=(GRAIN-VIG).astype(np.int16)
    for j in range(3): a[...,j]=np.clip(a[...,j].astype(np.int16)+delta,0,255)
    return Image.fromarray(a,'RGB')
def boot(d,x,y,s,angle=0,c='#6c4560'):
    A=cos(angle);B=sin(angle)
    def t(points):return [(x+s*(a*A-b*B),y+s*(a*B+b*A)) for a,b in points]
    ink(d,t([(-23,-22),(1,-22),(13,-11),(33,-4),(49,4),(52,14),(39,21),(-27,20),(-31,11)]),c,INK,4*s)
    ink(d,t([(-30,12),(-7,13),(31,12),(52,8),(54,15),(49,21),(-30,23)]),PAPER,INK,3*s)
    stroke(d,t([(9,-7),(17,-3),(26,-4)]),CREAM,3*s)
    stroke(d,t([(17,-2),(24,2),(32,1)]),CREAM,3*s)
    stroke(d,t([(-18,-11),(-8,-14),(0,-10)]),blend(c,PAPER,.5),3*s)
def body(d,X,Y,s,feet,t,expression='normal',ghost=False,hand=False,face_only=False):
    # 2D rig: hips at the origin; feet and knee solved independently per shot.
    lean=(sin(t*3.8)*4 + (10 if expression=='effort' else 0))
    def tr(points):return [(X+x*s,Y+y*s) for x,y in points]
    def limb(points,c,edge=INK,w=3):ink(d,tr(points),c,edge,w*s)
    def ll(pts,c,w=3):stroke(d,tr(pts),c,w*s)
    def dot(x,y,r,c,edge=None):roundc(d,(X+x*s,Y+y*s),r*s,c,edge,max(1,int(s*2.4)))
    def te(x,y,r):return (X+x*s,Y+y*s,r*s)
    coat='#b04c4b' if not ghost else '#78b396'
    pants='#395267' if not ghost else '#467674'
    if not face_only:
        for j,((fx,fy),col) in enumerate(zip(feet,[blend(pants,INK,.23),pants])):
            H0=(-9 if not j else 14,8)
            K0=knee((H0[0],-H0[1]),(fx,-fy),93,91)
            K=(K0[0],-K0[1])
            if hypot(fx-H0[0],fy-H0[1])>185:K=(mix(H0[0],fx,.49)+8,mix(H0[1],fy,.49))
            kx,ky=K
            # The silhouette narrows at the ankle, with linework that follows the bend.
            limb([(H0[0]-23,0),(H0[0]+20,4),(kx+17,ky-11),(fx+10,fy-12),(fx-12,fy-6),(kx-15,ky+6),(H0[0]-23,20)],col)
            ll([(H0[0]+10,12),(kx+5,ky-5),(fx-2,fy-14)],blend(col,PAPER,.28),3)
            ll([(kx-9,ky-12),(kx-3,ky-2),(kx+7,ky)],blend(col,INK,.4),2)
            angle=0 if fy>152 else -.15+(j*2-1)*.10*sin(t*4)
            boot(d,X+fx*s,Y+fy*s,.73*s,angle,'#674156' if not ghost else '#538077')
        # coat tail, shadow, torso and scarf loops
        limb([(-53,-84),(-32,-114),(31+lean,-109),(50+lean,-74),(34,3),(17,16),(-45,13),(-58,-4)],coat)
        limb([(-56,-26),(-28,-16),(-4,2),(37,6),(34,16),(-45,16)],blend(coat,INK,.24),None)
        ll([(-9+lean,-90),(-4,-62),(-9,-26),(-6,8)],blend(coat,INK,.60),3)
        for y in (-63,-43,-24,-6):dot(-1,y,2.7,GOLD)
        ll([(-46,-35),(-23,-41),(-19,-19),(-38,-15)],blend(coat,INK,.45),2)
        swing=sin(t*4.6)
        ax=55+35*swing; ay=-21+12*swing
        if hand:ax=100+8*sin(t*2);ay=-65+6*sin(t*2)
        limb([(26+lean,-98),(49+lean,-91),(58+swing*12,-64),(ax+4,ay-12),(ax+13,ay-2),(ax-2,ay+14),(45,-21),(31,-49),(22,-62)],blend(coat,PAPER,.10))
        limb([(ax+5,ay-8),(ax+18,ay-8),(ax+30,ay+2),(ax+23,ay+16),(ax+8,ay+15),(ax+1,ay+2)],'#d8996d')
        ll([(ax+17,ay+1),(ax+22,ay+6),(ax+19,ay+10)],'#905247',2)
        limb([(-41,-100),(-29,-112),(14+lean,-114),(29+lean,-104),(4,-90),(-20,-89)],'#e4aa52')
        limb([(-37,-102),(-49,-92),(-62,-67),(-78-8*sin(t*4),-76),(-65,-104),(-51,-113)],GOLD)
        ll([(-66,-89),(-57,-91),(-53,-103)],'#8a593e',3)
    def head(p):return [(x+lean*.7,y+sin(t*3.1)*1.8) for x,y in p]
    def hf(p,c,e=INK,w=3):limb(head(p),c,e,w)
    # Distinctive profile, asymmetrical outline, hair mass, eyelid and nose.
    hf([(-35,-178),(-28,-209),(0,-224),(32,-210),(45,-189),(47,-171),(61,-155),(49,-147),(49,-130),(32,-122),(9,-122),(-15,-119),(-34,-139)],'#e6ac78')
    hf([(-38,-170),(-48,-189),(-36,-215),(-9,-229),(19,-225),(38,-214),(46,-198),(30,-200),(25,-186),(7,-191),(-5,-174),(-21,-185),(-24,-153),(-37,-155)],'#4a3549')
    hf([(-31,-209),(-13,-219),(7,-221),(29,-211),(7,-214),(-11,-207),(-19,-194)],'#77516a',None)
    hf([(-31,-178),(-14,-178),(-8,-164),(-18,-151),(-31,-158)],'#dd946c')
    ll(head([(-23,-171),(-16,-167),(-20,-160)]),'#955748',2)
    blink=t%3.7>3.49
    eye=[(22,-177),(32,-185),(39,-180),(35,-170),(25,-172)] if expression=='surprise' else [(17,-176),(29,-181),(38,-176),(30,-171),(20,-173)]
    if blink:ll(head([(19,-174),(30,-173),(38,-175)]),INK,3)
    else:
        hf(eye,CREAM,INK,2)
        x,y=head([(32,-176)])[0];dot(x,y,3.8,INK)
    b=-5 if expression=='surprise' else 0
    ll(head([(16,-188+b),(28,-192+b),(39,-188+b)]),INK,3)
    if expression=='surprise':hf([(26,-142),(39,-140),(41,-132),(30,-132)],'#8c4447',INK,2)
    else:ll(head([(24,-139),(34,-138),(43,-141)]),'#8c4447',2)
    ll(head([(11,-153),(15,-149),(22,-150)]),'#c3775d',3)
    for k in range(3):
        x,y=head([(15+k*5,-159+(k%2)*3)])[0];dot(x,y,1.5,'#a76256')
def stair_y(x,left=410,floor=592,run=96,rise=51,n=6):
    return floor-rise*max(0,min(n,int((x-left)//run)+1))
def block_stairs(d,left=410,floor=592,run=96,rise=51,n=6,depth=110,b='#ae7768',lit=-1,hatch=True):
    tones=[blend(b,CREAM,.3),blend(b,CREAM,.16),blend(b,INK,.24)]
    for j in range(n-1,-1,-1):
        x=left+j*run;y=floor-(j+1)*rise
        dd=depth
        shape(d,[(x,y),(x+run,y),(x+run,floor+16),(x,floor+16)],tones[2],INK,3)
        shape(d,[(x,y),(x+dd,y-dd*.4),(x+dd,y-dd*.4+rise),(x,y+rise)],blend(b,INK,.11),INK,3)
        shape(d,[(x,y),(x+dd,y-dd*.4),(x+dd+run,y-dd*.4),(x+run,y)],tones[j%2] if lit!=j else GOLD,INK,3)
        line(d,[(x+3,y+1),(x+run-2,y+1)],blend(b,CREAM,.52),3)
        if hatch:
            for k in range(3):
                xx=x+15+k*29
                line(d,[(xx,y+10+k*3),(xx+11,y+10+k*3)],blend(b,INK,.38),1)
                line(d,[(xx+3,floor-11),(xx+22,floor-11)],blend(b,INK,.42),1)
def capsule(d,x,y,s,c=MINT,wig=0):
    w=59*s;h=281*s
    d.rounded_rectangle((x-w+wig,y-h,x+w+wig,y),radius=w,fill=blend(c,CREAM,.31),outline=INK,width=max(2,int(4*s)))
    d.rounded_rectangle((x-w+12*s+wig,y-h+11*s,x-w+25*s+wig,y-40*s),radius=7*s,fill=blend(c,CREAM,.69))
    dash(d,(x+wig,y-h+23*s),(x+wig,y-21*s),GREEN,max(2,3*s))
def climb(d,t,s=1.02,left=415,fy=594,scale=1.,xbase=230,good=False,style='normal',fixed=False):
    run=86*scale;rise=40*scale
    ep=min(.925,max(0,t/10.3))
    x=xbase+(ep*(790-xbase))
    if fixed:x=left+40
    v=((x-xbase)/(81*scale)); step=int(v); q=v-step
    center=lambda x:stair_y(x,left,fy,run,rise)
    vals=[]
    for j in (0,1):
        shift=(v+j*.5)%1
        k=v+j*.5-shift
        a=xbase+(k-j*.5)*81*scale;B=a+81*scale
        xp=mix(a,B,ease((shift-.51)/.49))
        if good:
            yy=mix(center(a),center(B),ease((shift-.51)/.49))-13*s
            yy-=53*s*sin(pi*clamp((shift-.51)/.49))
        else:yy=center(x+27*s)-11*s-22*s*sin(pi*clamp((shift-.51)/.49))
        vals.append((xp,yy))
    Y=(sum(f[1] for f in vals)/2 if good else center(x+21*s))-162*s
    f=[((p-x)/s,(g-Y)/s) for p,g in vals]
    body(d,x,Y,s,f,t,style,ghost=good)
    return x,Y,vals
def shade_floor(d,x,y,r,t=.0):
    ov(d,(x-r,y-9,x+r,y+14), '#493445')
def vignette(im,src,amount):
    if amount<=0:return im
    x0,y0,x1,y1=src
    w=int(W+(x1-x0-W)*amount); h=int(H+(y1-y0-H)*amount)
    x=int(x0*amount);y=int(y0*amount)
    return im.crop((x,y,x+w,y+h)).resize((W,H),Image.Resampling.BILINEAR)
def panel_line(d,x,y,num,txt,c=CREAM):
    roundc(d,(x,y),21,c,INK,3); type_(d,x,y-1,f'{num}',23)
    type_(d,x+32,y-1,txt,25,c,BOLD,'lm',sw=2)
def handprint(d,x,y,s,t,pale=CREAM):
    a=sin(t*4)*3
    raw=[(-24,22),(-39,7),(-43,-7),(-33,-16),(-26,-9),(-24,-35),(-17,-43),(-10,-35),(-11,-13),(1,-51),(12,-50),(10,-19),(20,-43),(30,-41),(27,-12),(37,-27),(44,-22),(39,4),(24,21),(18,32),(-8,34)]
    ink(d,[(x+i*s,y+(j+a)*s) for i,j in raw],pale,INK,4)
    stroke(d,[(x-22*s,y+9*s),(x-6*s,y-1*s),(x+11*s,y+5*s)],blend(pale,INK,.38),2)
def art(i,t):
    shot=0 if t<8.5 else 1 if t<18.1 else 2
    begin=[0,8.5,18.1][shot]
    g=t-begin
    p=ease(g/([8.5,9.6,11.9][shot]))
    set_id=[
      (0,4,2),(5,4,1),(4,5,4),(2,4,3),(5,4,2),(1,4,7),
      (6,7,7),(7,4,5),(5,4,5),(6,1,2),(3,4,2),(0,3,2)][i][shot]
    im=backdrop(i,set_id).copy();d=ImageDraw.Draw(im); a,b,deep,mid=PALETTES[i]
    if set_id<4:
        # Near vines, individual leaves falling at different speeds; foreground parallax.
        for j in range(12):
            x=(1081+j*119+g*(7+j%3))%1320-17; y=(j*67+g*(12+j%4))%720
            s=5+j%4;a0=g+j
            leaf=[(x+s*cos(a0+q),y+s*.56*sin(a0+q)) for q in (0,1.4,3.1,4.7)]
            shape(d,leaf,blend(GOLD,mid,.45+(j%3)*.15),None)
        vines(d,33,696,1.4,g*.7,deep);vines(d,1198,711,2.0,g*.56,blend(GREEN,deep,.4))
    if i in (0,4,10,11):
        if i==0 and shot==2 and g<4.2:
            d.rectangle((0,559,W,H),fill=blend(deep,INK,.44))
            body(d,424,828,2.75,[(-37,169),(50,167)],g,'surprise')
            pop(d,606,266,'',.46)
            type_(d,901,320,'It looks solid.',50,CREAM,SERIF,sw=2)
            type_(d,957,390,'So what went through?',41,CREAM,SERIF,sw=2)
        elif i==0 and shot==1:
            block_stairs(d,570,595,217,131,3,186,'#c67f61',0)
            x=mix(438,774,ease(g/4.1))
            y=595-mix(35,111,ease(g/4.1))
            angle=-.32+ease(g/4)*.2
            # The near stair face covers the portion that visually enters stone.
            before=im.crop((580,466,1055,593))
            shape(d,[(x-82,y-379),(x+43,y-379),(x+42,y-212),(x-7,y-29),(x-98,y-32),(x-46,y-211)],'#415569',INK,6)
            stroke(d,[(x+23,y-367),(x+13,y-216),(x-23,y-56)],'#748386',5)
            boot(d,x-47,y-32,2.42,angle)
            if g>3.4:
                alpha=ease((g-3.4)/.55)
                im.paste(Image.blend(im.crop((580,466,1055,593)),before,alpha),(580,466)); d=ImageDraw.Draw(im)
                roundc(d,(x-5,y+8),77+7*sin(g*3),None,CORAL,5); pop(d,x+24,y-65,'',min(1,g/5),CREAM)
                type_(d,235,460,'Wait.',77,INK,SERIF)
        elif i==4 and shot==1:
            L=395
            block_stairs(d,L,571,180,108,4,105,'#c07e87',0)
            x=mix(222,598,(g%4.6)/4.6)
            y=537-32*sin(pi*((g%4.6)/4.6))
            boot(d,x,y,1.48,-.18)
            prev=[(176,548),(281,491),(438,487),(667,547)]
            stroke(d,prev,CORAL,3)
            for px,py in prev: roundc(d,(px,py),5,GOLD,INK,1)
            if x>400:glyph(d,561,369,'RISER VS. STRIDE');arrow(d,(544,394),(456,475),CORAL)
        elif i==10 and shot==1:
            c0=Image.new('RGB',(W,H),PAPER);dl=ImageDraw.Draw(c0)
            dl.rectangle((650,0,W,H), fill='#bad0a6')
            for j in range(2):
                x=70+j*655
                block_stairs(dl,x+175,562,70,42,5,75,'#c38e76' if not j else '#8ca798',j)
                r=(g%5.7)/5.7; fx=x+80+320*r
                fy=stair_y(fx,x+175,562,70,42)
                body(dl,fx,fy-130,.76,[(-38,164),(41,137-(24 if j else -8)*sin(r*pi))],g*1.4,'effort',bool(j))
                type_(dl,x+215,78,'WALK CYCLE' if not j else 'PLANNED CONTACT',31)
            shape(dl,[(624,0),(646,0),(668,720),(640,720)],INK,None)
            im=c0; d=ImageDraw.Draw(im)
        elif i==11 and shot==1:
            block_stairs(d,300,620,142,58,6,175,'#b78e84')
            x=445+180*ease(g/8.7);base=stair_y(x,300,620,142,58)
            body(d,x,base-153,1.06,[(-52,158),(54,124)],g,'normal')
            ani=int(g//3)
            if ani==0:capsule(d,x+7,base+6,1.10,blend(MINT,CREAM,.20))
            if ani==1:stroke(d,[(x+12,base-159),(x+72,base-90),(x+57,base-24)],GOLD,7)
            if ani>=2:pop(d,x+56,base-14,'',.5)
            glyph(d,922,423,['MOVEMENT','POSE','CONTACT'][min(2,ani)])
        else:
            left=415
            block_stairs(d,left,594,86,40,6,128,'#b68678' if i!=0 else '#b9836d',1 if i==10 else -1)
            tm=g*.64+(.6 if i in (0,4) else 2.05)
            X,Y,feet=climb(d,tm,1.06 if shot!=2 else 1.02,left,594,1.,235,good=i in (10,11),style='surprise' if i==0 and shot==2 else 'normal')
            if i==0 and shot==0:
                if g<4.0:
                    type_(d,906,147,'THE STAIRCASE',66,CREAM,SERIF,sw=2)
                    type_(d,922,223,'BUG',83,GOLD,SERIF,sw=2)
                else:
                    fx,yy=feet[1];pop(d,fx,yy,'',.44)
            if i==0 and shot==2:
                type_(d,937,137,'But the stair is solid.',45,CREAM,SERIF,sw=2)
                pop(d,*feet[1],'',.47)
                im=vignette(im,(145,75,1170,668),p*.64)
            if i==4 and shot==0:type_(d,782,143,'A walk cycle.',54,CREAM,SERIF,sw=2)
            if i==10 and shot==2 and g>5:
                glyph(d,934,140,'WHEN A WALK IS NOT ENOUGH')
                arrow(d,(1085,198),(1085,87),GOLD)
            if i==11 and shot==2 and g>5:
                d.rounded_rectangle((86,90,598,317),radius=10,fill=CREAM,outline=INK,width=4)
                type_(d,342,147,'Next time you play,',45,INK,SERIF)
                type_(d,342,205,'watch the other foot.',49,INK,SERIF)
                type_(d,342,271,'THE STAIRCASE BUG',22,blend(INK,CORAL,.55),BOLD)
    elif i==1:
        if shot==0:
            body(d,635+24*sin(g*1.1),495,1.32,[(-53,145),(48,154)],g,'surprise')
            type_(d,955,153,'One character.',52,CREAM,SERIF,sw=2)
        if shot!=0:
            X=690 if shot==1 else 639+68*sin(g*.78);Y=466
            capsule(d,X,Y+188,1.57,MINT)
            if shot==2 or g<4.7:
                body(d,X,Y,1.14,[(-55,149),(53+33*sin(g*2),137)],g,'effort',hand=shot==2)
            if g>2:
                arrow(d,(385,355),(X-82,366),GOLD)
                glyph(d,296,352,'COLLISION SHAPE')
            if shot==2:
                pop(d,X+103,Y+156,'',.4,CREAM)
                if g>7.5: im=vignette(im,(200,106,1128,662),.3*ease((g-7.5)/3.4))
    elif i==2:
        block_stairs(d,870,571,133,73,3,77,mid)
        shift=44 if shot==0 else 0
        xx=383+min(1,(g%5.1)/4.5)*360
        for j in reversed(range(3)):
            if shot==1:
                capsule(d,xx-j*85-45,571,1.02,blend(MINT,PAPER,.43+j*.12))
        if shot==0:
            d.rectangle((382,288,507,570),outline=INK,width=4)
            type_(d,445,238,'Box',27)
            xx=748
        capsule(d,xx,571,1.02,MINT)
        if shot==0:type_(d,xx,239,'Capsule',27)
        if shot==1:arrow(d,(813,402),(875,402),CORAL)
        if shot==2:
            pop(d,875,500,'',.4)
            glyph(d,601,196,'SWEEP → HIT → RESPOND')
            for j,y in enumerate((235,300,365)):panel_line(d,172,y,j+1,('STOP','SLIDE','STEP')[j])
    elif i==3:
        block_stairs(d,664,581,149,95,3,94,mid,0)
        path=[(502,582),(502,430),(736,430),(736,485)]
        phase=shot
        if shot==2:phase=min(2,int((g%7.5)/2.5))
        local=(g%2.5)/2.5
        for h in range(3):
            aa=path[h];bb=path[h+1]
            dash(d,(aa[0],aa[1]-145),(bb[0],bb[1]-145),CREAM,5)
        u,v=path[phase],path[phase+1]
        capsule(d,mix(u[0],v[0],ease(local)),mix(u[1],v[1],ease(local)),1.13,MINT)
        arrow(d,(u[0]+40,u[1]-120),(v[0]+40,v[1]-120),CORAL)
        panel_line(d,139,188,phase+1,['RAISE','MOVE FORWARD','LAND'][phase])
    elif i==5:
        left=370
        depth=129
        block_stairs(d,left,602,139,75,5,depth,'#b48369',1)
        start=2 if shot==2 else 1
        sx=left+153+(76 if shot==2 else 25)*sin(g*.75)
        floor=stair_y(sx,left,602,139,75)
        body(d,520,391,1.02,[(-39,131),(69,80)],g,'effort')
        for k in range(start):
            xx=sx+k*91
            yy=stair_y(xx,left,602,139,75)
            dash(d,(xx,yy-240),(xx,yy-240+(238)*ease((g%3.6)/1.0)),CORAL,5)
            roundc(d,(xx,yy-1),10,GOLD,INK,2)
            if shot==1:arrow(d,(xx,yy-2),(xx,yy-100),GREEN,5)
        if shot==0:glyph(d,1017,416,'WHERE IS THE FLOOR?')
        if shot==1:glyph(d,970,288,'SURFACE NORMAL')
        if shot==2:
            glyph(d,sx,212,'HEEL');glyph(d,sx+91,175,'TOE')
    elif i in (6,7):
        if i==6 and shot==0:
            d.rounded_rectangle((226,80,1152,623),radius=16,fill=CREAM,outline=INK,width=4)
            body(d,517,404,1.09,[(-48,149),(65,138)],g)
            type_(d,856,189,'Work backward.',53,INK,SERIF)
            arrow(d,(910,424),(670,493),CORAL,6)
            glyph(d,904,471,'START AT THE FOOT')
        else:
            hip=(443+60*sin(g*.6),248+(68*ease(g/5) if i==7 and shot==2 else 0))
            foot=(776+(60 if i==6 else 146)*sin(.3+g*.6),494+25*cos(g*.8))
            if i==7 and shot==1:foot=(1044,499)
            l,m=214,204; dd=hypot(foot[0]-hip[0],foot[1]-hip[1])
            dx=(foot[0]-hip[0])/dd;dy=(foot[1]-hip[1])/dd
            end=(hip[0]+dx*min(dd,l+m-.1),hip[1]+dy*min(dd,l+m-.1))
            K0=knee((hip[0],-hip[1]),(end[0],-end[1]),l,m); K=(K0[0],-K0[1])
            if i==6 or shot<2:
                for j,(pos,r,shade) in enumerate(((hip,l,blend(GREEN,PAPER,.25)),(foot,m,blend(CORAL,PAPER,.29)))):
                    x,y=pos; d.arc((x-r,y-r,x+r,y+r),20+j*30,385*min(1,ease(g/1.2)+.16),fill=shade,width=4)
            dash(d,hip,foot,blend(mid,INK,.45),3)
            for aa,bb,col in [(hip,K,blend(GREEN,MINT,.11)),(K,end,CORAL)]:
                line(d,[aa,bb],INK,35);line(d,[aa,bb],col,26)
            for j,(x,y) in enumerate([hip,K,foot]):
                roundc(d,(x,y),19,GOLD if j!=2 else CREAM,INK,4)
                glyph(d,x+62,y-42,('HIP','KNEE','TARGET')[j])
            boot(d,*end,.9)
            if dd>l+m:
                dash(d,end,foot,INK,4);pop(d,*foot,'',.4,CORAL)
            if i==7 and shot==2:glyph(d,963,165,'MOVE THE HIPS')
    elif i==8:
        ground=563
        osc=(g%3.8)/3.8
        if shot==2:osc=(g%4.8)/4.8
        belt=0 if shot<2 else g*52
        for j in range(-2,14):
            x=(j*133+belt%133)
            shape(d,[(x,ground),(x+117,ground),(x+132,ground+65),(x+10,ground+65)],'#9aa389',INK,3)
            line(d,[(x+12,ground+17),(x+105,ground+17)],GOLD,2)
        xp=(480+100*osc) if shot==0 else (598+belt%133)
        zp=ground-23-(104*sin(pi*osc) if shot==0 else 0)
        body(d,528+osc*238,360,1.03,[(-63,177),((xp-(528+osc*238))/1.03,(zp-360)/1.03)],g*1.2,'effort')
        if shot>0:
            roundc(d,(xp,ground-4),23+4*sin(g*4),None,CORAL,5)
            roundc(d,(xp,ground-4),5,GOLD,INK,2)
        panel_line(d,154,182,shot+1,['SWING','PLANT','FOLLOW THE PLATFORM'][shot])
    elif i==9:
        if shot==0:
            type_(d,804,150,'Solid everywhere?',54,INK,SERIF)
            for row in range(9):
                for j in range(13):
                    x=364+j*59;y=251+row*41
                    ya=sin(j*.9+g*2)*14
                    if (j*13+row*17)%5!=0:
                        shape(d,[(x,y+ya),(x+58,y+ya+9),(x+32,y+39+ya)],blend(MINT,CREAM,.13*(j%4)),GREEN,2)
            body(d,540,451,1.4,[(-50,140),(61,141)],g,'surprise',hand=True)
        else:
            block_stairs(d,470,578,107,42,6,150,mid,1 if shot==2 else -1)
            y=412
            for j in range(5):
                x=525+j*106;yy=y-j*42
                line(d,[(x,yy),(x,yy+145)],INK,6)
                roundc(d,(x,yy),6,CREAM,INK,2)
            stroke(d,[(474,y+22),(639,y-29),(1014,y-174)],blend(CORAL,INK,.2),11)
            body(d,526+30*sin(g*.4),413,1.12,[(-54,134),(50,96)],g,'effort',hand=True)
            if shot==2:
                x=681+10*sin(g*2)
                handprint(d,948,302,.90,g)
                arrow(d,(909,315),(x,357),CORAL)
                pop(d,x,357,'',.33)
    # Open/close as though a printed vignette is coming in and out of view.
    if g<.22 and shot>0:
        bar=int(W*(1-ease(g/.22)))
        ImageDraw.Draw(im).polygon([(0,0),(bar,0),(max(0,bar-112),H),(0,H)],fill=deep)
    if os.getenv('GRAIN')=='1':im=print_finish(im,i,g)
    return im
def render(i):
    out=OUT/f'{i:02}.mp4'
    enc=sp.Popen(['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-an','-vf','format=yuv420p','-c:v','libx264','-threads','2','-preset','veryfast','-crf',os.environ.get('CRF','26'),'-g',str(FPS*2),str(out)],stdin=sp.PIPE)
    for n in range(30*FPS):enc.stdin.write(art(i,n/FPS).tobytes())
    enc.stdin.close()
    if enc.wait():raise RuntimeError(i)
    print(out,flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['boards']:
        for i in range(12):
            for j,t in enumerate((4.7,14.1,25.3)): art(i,t).resize((640,360),Image.Resampling.LANCZOS).save(OUT/f'board-{i:02}-{j}.jpg',quality=91)
    else:
        for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(12)):render(i)
