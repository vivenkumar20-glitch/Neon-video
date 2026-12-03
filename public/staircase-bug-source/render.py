"""The Staircase Bug. All visual art is drawn procedurally with Pillow."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from math import sin,cos,pi,hypot,sqrt,atan2
import subprocess as sp, numpy as np, sys, json, os
from functools import lru_cache
W,H=1280,720
FPS=int(os.getenv('FPS','30'))
S=Path(__file__).resolve().parent
STORY=json.loads((S/'story.json').read_text())
OUT=S/'video'; OUT.mkdir(exist_ok=True)
WHITE='#f1f4ef'; LIGHT='#bfcad3'; DIM='#788da0'; AQUA='#54e4ce'; AMBER='#ffba6c'; RED='#ff737e'; BLUE='#39809f'; DARK='#172739'; INK='#0b131f'
COLORS=[AMBER,AQUA,AQUA,AMBER,RED,AQUA,AQUA,AMBER,AMBER,RED,AQUA,AQUA]
REG='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
SERIF='/usr/share/fonts/opentype/urw-base35/P052-Bold.otf'
MONO='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
@lru_cache(None)
def font(size,path=REG):
    try: return ImageFont.truetype(path,size)
    except OSError: return ImageFont.truetype(BOLD,size)
def clamp(v): return min(1,max(0,v))
def ease(v): v=clamp(v);return v*v*(3-2*v)
def mix(a,b,t): return a+(b-a)*t
def blend(a,b,k):
    return tuple(int(mix(x,y,k)) for x,y in zip(rgb(a),rgb(b)))
@lru_cache(None)
def rgb(h):
    if isinstance(h,tuple):return h
    return tuple(int(h[i:i+2],16) for i in (1,3,5))
def label(d,xy,s,size=24,c=WHITE,f=REG,anchor='la'):
    d.text(xy,s,font=font(size,f),fill=c,anchor=anchor)
def ln(d,points,c=WHITE,w=2):
    d.line(points,fill=c,width=max(1,int(w)),joint='curve')
def dot(d,p,r,c,outline=None,w=1):
    x,y=p; d.ellipse((x-r,y-r,x+r,y+r), fill=c,outline=outline,width=w)
def pill(d,box,rad,fill=None,outline=None,w=1):
    d.rounded_rectangle(box,radius=rad,fill=fill,outline=outline,width=w)
def arrow(d,a,b,c=AQUA,w=3,head=11):
    ln(d,[a,b],c,w); q=atan2(b[1]-a[1],b[0]-a[0])
    d.polygon([b,(b[0]-head*cos(q-.54),b[1]-head*sin(q-.54)),(b[0]-head*cos(q+.54),b[1]-head*sin(q+.54))],fill=c)
def dash(d,a,b,c=DIM,w=2,segment=8):
    l=max(1,hypot(b[0]-a[0],b[1]-a[1]))
    for q in range(0,int(l),2*segment):
        p=q/l; r=min(1,(q+segment)/l)
        ln(d,[(mix(a[0],b[0],p),mix(a[1],b[1],p)),(mix(a[0],b[0],r),mix(a[1],b[1],r))],c,w)
def wrap(d,x,y,s,fw,sz,c=WHITE,f=REG,lh=None):
    line=''
    for word in s.split():
        if line and d.textlength(line+' '+word,font=font(sz,f))>fw:
            label(d,(x,y),line,sz,c,f);y+=lh or int(sz*1.2);line=word
        else:line=(line+' '+word).strip()
    if line:label(d,(x,y),line,sz,c,f)
def background(i):
    Y,X=np.ogrid[:H,:W]; r=np.sqrt(((X-(930 if i%2==0 else 790))/870)**2+((Y-415)/705)**2)
    l=np.maximum(0,1-r)**2
    base=np.array([8,14,23]); glow=np.array([21,40,51]) if i not in (4,9) else np.array([46,28,43])
    a=base.reshape(1,1,3)+l[:,:,None]*glow.reshape(1,1,3)
    rng=np.random.default_rng(101+i); a+=rng.normal(0,.65,(H,W,1))
    return Image.fromarray(np.clip(a,0,255).astype('uint8'),'RGB')
class Space:
    def __init__(self,d,x,y,z=1,img=None): self.d=d; self.x=x;self.y=y;self.z=z;self.img=img
    def p(self,x,h=0,z=0): return (self.x+self.z*(x+.5*z),self.y-self.z*(h+.31*z))
    def lines(self,coords,c,w=2):ln(self.d,[self.p(*p) for p in coords],c,w*self.z)
    def poly(self,coords,fill): self.d.polygon([self.p(*p) for p in coords],fill=fill)
    def point(self,x,h,z,r,c):dot(self.d,self.p(x,h,z),max(2,r*self.z),c)
    def trace(self,x,top,bottom,z=25,c=AQUA,q=1.):
        a=self.p(x,top,z); b=self.p(x,mix(top,bottom,q),z)
        dash(self.d,a,b,c,2,6)
        if q>.98:
            dot(self.d,b,4,c)
            dot(self.d,b,11,None,c,1)
    def grid(self,t):
        for z in range(-30,166,24): self.lines([(-160,0,z),(425,0,z)],'#243647',1)
        for x in range(-150,430,30): self.lines([(x,0,-35),(x,0,165)],'#243647',1)
    def stairs(self,flat=False,wire=False,lit=-1,front=True):
        for n in range(4,-1,-1):
            x=n*70; h=0 if flat else 34*(n+1)
            zz=113
            if front and h:
                self.poly([(x,0,0),(x+70,0,0),(x+70,h,0),(x,h,0)],'#233a50' if lit!=n else '#385272')
                self.poly([(x,h-34,0),(x,h-34,zz),(x,h,zz),(x,h,0)],'#253c53' if not wire else '#1e3445')
            color=('#627887' if lit==n else ('#4b5c73' if n%2==0 else '#41576d')) if not flat else '#324b5b'
            self.poly([(x,h,0),(x+70,h,0),(x+70,h,zz),(x,h,zz)],color)
            if wire:
                for m in range(5):
                    self.lines([(x+m*14,h,0),(x+m*14+14,h,zz)], '#8b7894',1)
                    self.lines([(x+m*14,h,0),(x+m*14,h,zz)], '#8b7894',1)
            self.lines([(x,h,zz),(x,h,0),(x+70,h,0)], AMBER if lit==n else '#8a9baa',2)
    def capsule(self,x,base,z=36,accent=AQUA,solid=True):
        px,y=self.p(x,base,z); sc=self.z
        box=(px-32*sc,y-200*sc,px+32*sc,y)
        pill(self.d,box,32*sc,blend(INK,accent,.13) if solid else None,accent,max(1,int(sc*2.4)))
        if solid: dash(self.d,(px,y-187*sc),(px,y-12*sc),blend(INK,accent,.55),1,5)
        return px,y
def ground(x): return max(0,min(170,34*(int(x//70)+1)))
def knee(a,b,l=56,m=55):
    dx=b[0]-a[0];dy=b[1]-a[1];v=max(.01,hypot(dx,dy));d=min(v,l+m-.01)
    ux,uy=dx/v,dy/v;h=(l*l-m*m+d*d)/(2*d);r=sqrt(max(0,l*l-h*h))
    return (a[0]+ux*h-uy*r,a[1]+uy*h+ux*r)
def human(s,x,h,L,R,t,rig=False,z=44,color=AQUA,exposed=False):
    d=s.d; sc=s.z; hip=(x,h); chest=(x+8,h+57); sh=(x+7,h+53)
    head=s.p(x+12,h+80,z); hip2=s.p(*hip,z); ch=s.p(*chest,z)
    paint=blend(INK,color,.8)
    for i,(foot,depth) in enumerate([(R,z+17),(L,z-13)]):
        shade=blend(INK,color,.48 if i==0 else .82)
        k=knee(hip,foot)
        pts=[s.p(*pos,depth) for pos in [hip,k,foot]]
        ln(d,pts,'#070d16',max(4,19*sc))
        ln(d,pts,shade,max(3,13*sc))
        dot(d,pts[1],max(3,6*sc),shade)
        fx,fh=foot
        shoe=[(fx-8,fh+8,depth),(fx+8,fh+7,depth),(fx+19,fh+2,depth),(fx+20,fh-3,depth),(fx-9,fh-3,depth)]
        s.poly(shoe,WHITE if i else '#859aa7')
        s.lines([(fx-8,fh-3,depth),(fx+20,fh-3,depth)],RED if exposed and i else '#33495d',3)
        if rig:
            ln(d,pts,WHITE,1)
            for j,p in enumerate(pts):dot(d,p,4 if j==2 else 3,AQUA if j==2 else AMBER)
    ln(d,[hip2,ch],'#07101a',37*sc)
    ln(d,[hip2,ch],paint,29*sc)
    side=s.p(x+16,h+32,z-3)
    ln(d,[s.p(x+14,h+48,z-3),side,s.p(x+7,h+19,z-3)],blend(WHITE,color,.65),4*sc)
    for j in (1,0):
        swing=(1 if j else -1)*sin(t*2*pi)
        az=z+(9 if j else -10)
        ar=[s.p(*sh,az),s.p(x-9+21*swing,h+28,az),s.p(x+15+33*swing,h+13+6*cos(t*2*pi),az)]
        ln(d,ar,blend(INK,color,.55 if j else .95),9*sc)
        dot(d,ar[-1],5*sc,'#ebc59a')
    dot(d,head,15*sc,'#f0cc9e','#121e2d',2)
    hx,hy=head
    d.pieslice((hx-17*sc,hy-18*sc,hx+17*sc,hy+17*sc),180,350,fill='#273b54')
    ln(d,[(hx+5*sc,hy+1*sc),(hx+11*sc,hy+1*sc)],'#192739',3*sc)
    dot(d,hip2,3,AMBER)
def label_tag(d,x,y,text,c):
    wid=d.textlength(text,font=font(16,MONO))+24
    pill(d,(x,y,x+wid,y+32),5,'#122337','#34465a'); label(d,(x+12,y+6),text,16,c,MONO)
def occlude_feet(s,feet,depths):
    if s.img is None:return []
    patches=[]
    for (x,h),z in zip(feet,depths):
        x0,y0=s.p(x,h,z)
        for n in range(5):
            floor=34*(n+1)
            if h+3>=floor:continue
            xleft,ytop=s.p(n*70,floor,z)
            xright,_=s.p((n+1)*70,floor,z)
            box=(max(0,int(xleft),int(x0-13*s.z)), max(0,int(ytop),int(y0-14*s.z)),
                 min(W,int(xright),int(x0+23*s.z)),min(H,int(y0+5*s.z)))
            if box[0]<box[2] and box[1]<box[3]:patches.append((box,s.img.crop(box)))
    return patches
def path_walk(s,t,phase,corrected=False,c=AQUA,rig=False,cut=False):
    gl=(t%7.5)/7.5
    prog=ease(gl)
    x=-45+299*prog
    r=prog*5.2
    i=int(r); p=r-i
    sa=58
    one=i*sa-63
    left=one+(sa if i%2==0 else 0);right=one+(0 if i%2==0 else sa)
    if i%2==0: right+=2*sa*ease(p)
    else:left+=2*sa*ease(p)
    lift=max(0,sin(p*pi))*(49 if corrected else 17)
    base=ground(x)
    if corrected:
        first,last=ground(one),ground(one+2*sa)
        swing=mix(first,last,ease(p))+4+lift
        parked=ground(one+sa)+4
        L=(left,swing if i%2 else parked);R=(right,parked if i%2 else swing)
        h=(L[1]+R[1])*.48+96
    else:
        bh=ground(x-27)*.50+ground(x+20)*.50+3
        L=(left,bh+(lift if i%2 else 0));R=(right,bh+(lift if not i%2 else 0))
        h=bh+100+3*sin(r*2*pi)
    patches=occlude_feet(s,(L,R),(31,61)) if cut and not corrected else []
    human(s,x,h,L,R,r,rig,color=c,exposed=not corrected and L[1]<ground(left))
    for b,im in patches:s.img.paste(im,b)
    return x,h,L,R
def scene(i,t,bg):
    story=STORY[i]; mode=story['mode']; c=COLORS[i]
    fr=bg.copy();d=ImageDraw.Draw(fr)
    cuts=[0,7.25,14.5,22,30]
    beat=max(k for k in range(4) if t>=cuts[k]); q=(t-cuts[beat])/(cuts[beat+1]-cuts[beat])
    swell=.5+.5*sin(t*1.6)
    # Subtle parallax field and calibration marks add depth, not decoration over text.
    for k in range(49):
        x=498+((k*137+int(t*(k%4+1)*2))%729); y=115+((k*79)%495)
        dot(d,(x,y),1,'#30434e' if k%3==0 else '#233845')
    for x,y,hx,hy in [(517,116,1,1),(1220,116,-1,1),(517,627,1,-1),(1220,627,-1,-1)]:
        ln(d,[(x+15*hx,y),(x,y),(x,y+15*hy)],'#3a5363',2)
    ln(d,[(53,77),(1227,77)],'#263847',1)
    label(d,(53,45),'FIELD NOTES   /   GAME ANIMATION',17,WHITE,MONO)
    label(d,(1227,45),f'EXPLAINER   /   {i+1:02d}',17,c,MONO,'ra')
    s=Space(d,670+5*sin(t*.34),568+3*cos(t*.5),1.27 if mode=='intro' else 1.2,fr)
    if mode in ('intro','final'):
        # Hand-built urban silhouette and selective window lights.
        for row in range(2):
            for j in range(12):
                x=519+j*61+row*19+(7-row*3)*sin(t*.12)
                y=520-row*35; w=35+(j*7+row*3)%32; bh=68+(j*37+row*23)%166
                shade='#1c3341' if row else '#192936'
                if x+w>1217:continue
                d.polygon([(x,y),(x,y-bh),(x+w-11,y-bh),(x+w,y-bh+8),(x+w,y)],fill=shade)
                for k in range(int((bh-13)/16)):
                    for n in range(int((w-9)/12)):
                        if (j*5+k*7+n*2+row)%7<2:
                            xx=x+7+n*12; yy=y-bh+12+k*16
                            d.rectangle((xx,yy,xx+3,yy+5),fill='#46515b' if row else '#394859')
        ln(d,[(520,522),(1219,522)],'#354b53',2)
    if mode not in ('ik','compare','plant','final'):
        s.grid(t)
    if mode=='intro':
        s.stairs(lit=1 if beat==1 else -1)
        tt=t if beat==0 else 3.38 if beat==1 else (t-cuts[beat])*(.8 if beat==2 else .43)+2.4
        x,h,L,R=path_walk(s,tt,beat,c=c,cut=beat<2)
        foot=L if L[1]-ground(L[0])<R[1]-ground(R[0]) else R
        if beat>0:
            point=s.p(*foot,31)
            dot(d,point,24+4*swell,None,RED,3)
            if beat==1:
                arrow(d,(point[0]-79,point[1]-45),(point[0]-24,point[1]-9),RED,2)
                label_tag(d,point[0]-203,point[1]-76,'REPLAY  /  0.25×',RED)
            if beat==3:s.capsule(x,ground(x),44,AQUA,False)
    elif mode=='layers':
        s.stairs(flat=beat<3)
        x=74+67*sin((t/6)*pi)
        h=100+(ground(x) if beat==3 else 0)
        y=h-97
        if beat==1:
            s.capsule(x,y,42,c); label_tag(d,930,203,'MOVEMENT',c)
        else:
            if beat>=2:s.capsule(x,y,42,c,False)
            L=(x-20+30*sin(t*2),y+max(0,15*sin(t*2)))
            R=(x+20-30*sin(t*2),y+max(0,-15*sin(t*2)))
            human(s,x,h,L,R,t*.4,beat>=2,44,c,beat==3)
            label_tag(d,930,203,'VISIBLE MESH' if beat==0 else 'POSE + COLLISION',c)
            if beat==3:
                pp=s.p(*L,31);dot(d,pp,16+3*swell,None,RED,2)
    elif mode=='capsule':
        s.stairs(flat=beat==0)
        x=mix(-110,52,ease((t%5.8)/4.0))
        if beat==0:
            xp,yp=s.p(x,0,42)
            pill(d,(xp-32*s.z,yp-200*s.z,xp+32*s.z,yp),3,None,'#69788e',2)
            x+=10
        else:
            for off in (145,112,78,44): 
                if x-off>-160:s.capsule(x-off,0,42,'#326477',False)
            if beat==3:x=min(x,-6)
        xx,yy=s.capsule(x,0,42,c)
        if beat in (1,2,3):
            arrow(d,s.p(-142,92,42),s.p(-8,92,42),c,3)
        if beat>=2:
            p=s.p(0,34,42);dot(d,p,9+3*swell,None,AMBER,3)
            label_tag(d,911,310,'CONTACT',AMBER)
    elif mode=='step':
        s.stairs(lit=0)
        track=[(-37,0),(-37,69),(44,69),(44,35)]
        # Repeat the complete path in the final beat.
        qq=(q*3 if beat==3 else beat+ease(q*1.55))
        seg=min(2,int(qq))
        x=mix(track[seg][0],track[seg+1][0],ease(qq-seg))
        base=mix(track[seg][1],track[seg+1][1],ease(qq-seg))
        for a,b in zip(track,track[1:]):
            aa=s.p(a[0],a[1]+98,48);bb=s.p(b[0],b[1]+98,48);dash(d,aa,bb,'#7d6e5c',2,7)
        s.capsule(x,base,48,c)
        a,b=track[seg],track[seg+1]
        arrow(d,s.p(a[0]+50,a[1]+98,48),s.p(b[0]+50,b[1]+98,48),c,4)
        label_tag(d,943,333,['RAISE','FORWARD','DOWN'][seg],c)
    elif mode=='phase':
        s.stairs(flat=beat==0,lit=0 if beat>0 else -1)
        r=ease((t%4.5)/4.5)
        if beat>=2:r=ease(min(.69,(t%5)/5))/.68
        xx=-96+105*r
        H0=101+(16*ease(r) if beat else 0)
        F=(xx+23,4+18*sin(r*pi)); B=(xx-32,4)
        patches=occlude_feet(s,(F,B),(31,61)) if beat==1 or beat==2 else []
        human(s,xx,H0,F,B,t*.2,False,color=RED if beat>=2 else AQUA,exposed=beat>=2)
        for b,im in patches:s.img.paste(im,b)
        if beat>=1:
            p=s.p(*F,31)
            dot(d,p,17+4*swell,None,RED,3)
            dash(d,s.p(0,34,29),s.p(115,34,29),AMBER,2)
            label_tag(d,908,429,'SOLE BELOW TREAD',RED)
    elif mode=='trace':
        s.stairs(lit=1 if beat>=1 else 0)
        x=58+36*sin(t*.72)
        foot=(x,ground(x)+5)
        human(s,x-18,101+ground(x-43),foot,(x-51,ground(x-51)+5),t*.22,True,color=AQUA)
        vals=[x] if beat<3 else [x-13,x+20]
        for n,a in enumerate(vals):
            h=ground(a); s.trace(a,h+153,h,32+n*4,c,mix(.2,1,ease((t%2.8)/1.4)))
            if beat>0:arrow(d,s.p(a,h,32+n*4),s.p(a,h+39,32+n*4),AMBER,2,7)
        label_tag(d,956,286,'SURFACE NORMAL' if beat==2 else ('HEEL / TOE' if beat==3 else 'DOWNWARD TRACE'),c)
    elif mode in ('ik','reach'):
        A=(826,267 if mode=='ik' else 246+72*ease(q)*int(beat>=2))
        F=(947+46*sin(t*.7),460+30*cos(t*.56))
        if mode=='reach': F=(994+min(60,q*66),507)
        l,m=153,133
        v=max(.01,hypot(F[0]-A[0],F[1]-A[1])); feasible=v<=l+m
        U=(A[0]+(F[0]-A[0])*min(1,(l+m-.1)/v),A[1]+(F[1]-A[1])*min(1,(l+m-.1)/v))
        K0=knee((A[0],-A[1]),(U[0],-U[1]),l,m); K=(K0[0],-K0[1])
        rr=min(1,ease(q*2))
        for cent,rad,shade in [(A,l,'#496b7a'),(F,m,'#575c84')]:
            if beat>0:
                d.arc((cent[0]-rad,cent[1]-rad,cent[0]+rad,cent[1]+rad),0,360*rr,fill=shade,width=2)
        if mode=='reach':
            d.arc((A[0]-l-m,A[1]-l-m,A[0]+l+m,A[1]+l+m),7,126,fill='#80694a',width=2)
            ln(d,[(647,F[1]+28),(1181,F[1]+28)],'#536276',2)
        dash(d,A,F,DIM,2)
        c2=c if feasible else RED
        ln(d,[A,K,U],'#081019',21);ln(d,[A,K,U],c2,12)
        for p,st in [(A,'HIP'),(K,'KNEE'),(F,'TARGET')]:
            dot(d,p,9,INK,c2,3); label(d,(p[0]+14,p[1]-9),st,16,WHITE,MONO)
        if not feasible:dash(d,U,F,RED,3,6)
        if feasible:ln(d,[U,(U[0]+34,U[1]+4)],WHITE,9)
        if mode=='reach' and beat>=2:arrow(d,(A[0]-45,225),(A[0]-45,A[1]-6),AMBER,3)
    elif mode=='plant':
        g=524
        for n in range(9):
            xx=590+n*61-(t*14%61 if beat==3 else 0)
            pill(d,(xx,g+5,xx+58,g+34),3,'#2b4054','#4d6378')
        anchor=827+(q*105 if beat==3 else 0)
        drift=60*ease(q) if beat in (0,2) else 0
        foot=(anchor+drift,g-14-48*sin(pi*q) if beat in (0,2) else g-14)
        hp=(754+212*ease(q)+(q*105 if beat==3 else 0),310)
        K=knee((hp[0],-hp[1]),(foot[0],-foot[1]),111,108); K=(K[0],-K[1])
        ln(d,[hp,K,foot],c,14);dot(d,hp,10,WHITE);dot(d,K,7,WHITE)
        ln(d,[foot,(foot[0]+35,foot[1]+5)],WHITE,12)
        if beat in (1,3):
            dot(d,(foot[0],g+1),14+4*swell,None,c,2);dot(d,(foot[0],g+1),4,c)
        xx=605; wid=555
        for j,(ratio,nm) in enumerate([(.40,'SWING'),(.42,'CONTACT'),(.18,'LIFT')]):
            rr=wid*ratio;fill='#583f33' if (beat==j or beat==3 and j==1) else '#233448'
            pill(d,(xx,579,xx+rr-4,610),4,fill);label(d,(xx+12,586),nm,14,c,MONO);xx+=rr
    elif mode=='mesh':
        s.stairs(lit=1,wire=True)
        bx=725;by=529
        for a in range(5):
            for b in range(4):
                p0=s.p(-4+b*32,a*32,95)
                p1=s.p(-4+b*32,(a+1)*32,95)
                p2=s.p(-4+(b+1)*32,(a+1)*32,95)
                ln(d,[p0,p1,p2,p0],'#93667e',1)
        xx=9+23*sin(t*1.05)
        human(s,xx,133,(xx+27,39),(xx-29,6),t*.42,beat>=1,color=AMBER)
        if beat>=2:
            p=s.p(xx+75,143,60); dot(d,p,10,None,AQUA,2); arrow(d,s.p(xx+28,145,32),p,AQUA)
            label_tag(d,947,229,'HAND TARGET',AQUA)
    elif mode=='compare':
        d.rectangle((512,115,1218,627),fill='#132132',outline='#354c5f',width=2)
        ln(d,[(865,128),(865,609)],'#486075',1)
        for j in range(2):
            ss=Space(d,579+j*347,545,.65,fr)
            ss.grid(t);ss.stairs()
            x,h,F,B=path_walk(ss,t*.9,beat,bool(j),AQUA if j else AMBER,beat>0 and bool(j),not j)
            label_tag(d,545+j*343,148,'CORRECTED' if j else 'BASE WALK',AQUA if j else AMBER)
            if beat>=1:
                fx,fy=ss.p(*F,30);dot(d,(fx,fy),14,None,AQUA if j else RED,2)
    elif mode=='final':
        s.stairs(lit=beat if beat<3 else -1)
        x,h,F,B=path_walk(s,t*.7,beat,True,AQUA,beat==1)
        if beat==0:s.capsule(x,ground(x),45,AQUA,False)
        if beat>=2:
            for foot in (F,B):
                xx,yy=s.p(foot[0],ground(foot[0]),37)
                dot(d,(xx,yy),9+3*swell,None,AMBER,2)
    # Slow optical push into the freeze-frame. This crops the stage only.
    if mode=='intro' and beat==1:
        zoom=1+.19*ease(q*1.65)
        box=(518,119,1218,624)
        crop=fr.crop(box)
        cw,ch=crop.size
        ww=int(cw/zoom);hh=int(ch/zoom)
        cx=int((cw-ww)*.59);cy=int((ch-hh)*.84)
        fr.paste(crop.crop((cx,cy,cx+ww,cy+hh)).resize((cw,ch),Image.Resampling.BICUBIC),(box[0],box[1]))
    # Foreground typography is kept stable while the shot moves.
    d.rectangle((0,100,480,634),fill='#0c1520')
    d.rectangle((53,142,111,146),fill=c)
    label(d,(53,165),f'{i+1:02d}  /  12',16,c,MONO)
    wrap(d,51,207,story['title'],420,58,WHITE,SERIF,60)
    label(d,(53,392),'LOOK HERE',14,DIM,MONO)
    wrap(d,53,425,story['beats'][beat],395,28,WHITE,BOLD,36)
    for j in range(4):
        a=53+j*68; d.rectangle((a,551,a+56,553),fill=c if j<beat else '#26394b')
        if j==beat:d.rectangle((a,551,max(a+1,a+56*min(1,q)),553),fill=c)
    ln(d,[(53,647),(1227,647)],'#263847',1)
    label(d,(53,672),'THE STAIRCASE BUG',16,LIGHT,MONO)
    label(d,(1227,672),f'{int(i*30+t)//60:02d}:{int(i*30+t)%60:02d}  /  06:00',16,LIGHT,MONO,'ra')
    if mode=='final' and t>=26:
        p=ease((t-26)/.7)
        b=(517,120,1218,625)
        tile=Image.new('RGB',(701,505),'#102130')
        f=ImageDraw.Draw(tile)
        label(f,(29,31),'END NOTES   /   01',19,AQUA,MONO)
        label(f,(28,89),'Watch the other foot.',49,WHITE,SERIF)
        wrap(f,29,173,'Original procedural illustrations and motion. Reconstructed examples, not game footage.',645,25,LIGHT)
        ln(f,[(28,259),(669,259)],'#496272',1)
        label(f,(29,289),'FURTHER READING',17,AQUA,MONO)
        label(f,(29,325),'Unity Manual: Character Controller',24,WHITE)
        label(f,(29,365),'Unreal Engine: IK Setups & Speed Planting',24,WHITE)
        label(f,(29,442),'Source and references are in the repository.',19,LIGHT)
        fr.paste(Image.blend(fr.crop(b),tile,p),(517,120))
    # Quick exposure transition, never a fade to black between chapters.
    vis=.79+.21*ease(t/.38)
    return fr if vis>.999 else Image.blend(Image.new('RGB',(W,H),'#0b1420'),fr,vis)
def render(i):
    bg=background(i)
    out=OUT/f'{i:02}.mp4'
    enc=sp.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-vf','format=yuv420p','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','23',str(out)],stdin=sp.PIPE)
    for n in range(30*FPS):enc.stdin.write(scene(i,n/FPS,bg).tobytes())
    enc.stdin.close()
    if enc.wait():raise RuntimeError(i)
    print(out,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='still':
        for i in range(12): scene(i,16.5,background(i)).save(OUT/f'preview-{i:02}.jpg',quality=85)
    else:
        for i in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(12)):render(i)
