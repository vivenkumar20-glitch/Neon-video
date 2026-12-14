import bpy, math, random, os
from mathutils import Vector
from math import pi,sin,cos,exp,sqrt
R=random.Random(27416)
bpy.ops.wm.read_factory_settings(use_empty=True)
S=bpy.context.scene
S.name="From Letters to a White Flower"
S.render.engine='CYCLES'
S.cycles.samples=10
S.cycles.use_denoising=False
S.cycles.max_bounces=0
S.cycles.transparent_max_bounces=0
S.render.resolution_x=S.render.resolution_y=768
S.render.resolution_percentage=100
S.render.fps=24
S.frame_start=1
S.frame_end=216
S.world=bpy.data.worlds.new("Near-black violet")
S.world.use_nodes=True
S.world.node_tree.nodes['Background'].inputs[0].default_value=(.00065,.0005,.0015,1)
S.world.node_tree.nodes['Background'].inputs[1].default_value=1
S.view_settings.view_transform='Standard'
all_points=[]
pal=[("Pearl shadow",(.72,.72,.72),.54),("Pearl",(.89,.89,.89),1.12),("Ivory",(.96,.96,.96),1.57),("Silver",(.99,.99,.99),1.73),("Starlight",(1,1,1),2.50),("Heart",(1,1,1),1.64)]
def point(p,b,c,s,mag=.5,duration=.49):
 x,y,z=p
 angle=R.uniform(0,2*pi)
 spin=mag*R.uniform(.4,1.4)
 start=(x+cos(angle)*spin,y+sin(angle)*spin,z-R.uniform(-.14,.4)*mag)
 all_points.append((tuple(p),start,b,c,s,duration,R.random()))
def stem(t):
 return (.12*sin(t*pi*1.35)-.12*(1-t),.09*sin(4*t),.14+2.76*t)
for i in range(1900):
 t=R.random()
 a=R.random()*2*pi
 x,y,z=stem(t)
 r=(.021+.013*t)*sqrt(R.random())
 point((x+r*cos(a),y+r*sin(a),z+R.gauss(0,.014)),.35+2.16*t+R.random()*.38,R.choices([1,2,3,4],[1,15,71,13])[0],R.uniform(.003,.008),.23)
# Two curled leaves and their silver midribs.
for j,(h,ang,L,W) in enumerate(((.26,2.98,1.06,.28),(.44,.20,1.19,.24))):
 a=Vector((cos(ang),sin(ang),0)); d=Vector((-sin(ang),cos(ang),0))
 base=Vector(stem(h))
 for i in range(1800):
  u=R.random(); edge=i<410; vein=410<=i<595
  v=(R.choice([-1,1])*R.uniform(.94,1) if edge else R.gauss(0,.04) if vein else R.uniform(-1,1))
  w=sin(pi*u)**.86
  p=base+a*(L*u)+d*(W*w*v)+Vector((0,0,.49*u+.21*sin(pi*u)-.10*v*v*w+.08*v*w))
  p+=Vector([R.gauss(0,.008) for _ in range(3)])
  c=R.choices([0,1,2,3,4],[1,3,15,50,8] if edge or vein else [38,46,18,8,1])[0]
  point(p,1.48+j*.44+u*1.10+R.random()*.28,c,R.uniform(.003,.008),.4)
base=Vector(stem(1))
# Three unequal, overlapping whorls: open rim, satin cup, raised inner petals.
for ring,(N,n,L,H,W,lo,shift) in enumerate(((7,1320,1.52,1.02,.41,2.95,.34),(5,1110,1.07,1.35,.34,3.63,.69),(4,970,.68,1.49,.22,4.21,.26))):
 for j in range(N):
  a0=2*pi*j/N+shift+R.uniform(-.13,.13)
  a=Vector((cos(a0),sin(a0),0)); d=Vector((-sin(a0),cos(a0),0))
  ell=L*R.uniform(.91,1.07); hh=H*R.uniform(.91,1.10)
  skew=R.uniform(-.21,.24); lag=.37*j/N+R.uniform(-.07,.07)
  for i in range(n):
   u=R.random()
   edge=i<220
   vein=220<=i<285
   v=(R.choice([-1,1])*R.uniform(.94,1) if edge else R.gauss(0,.045) if vein else R.uniform(-1,1))
   width=W*sin(pi*u)**.80*(.70+.35*u)
   lip=(u**5)*(.12+.06*sin(j))
   p=base+a*(ell*(u**1.21)+.15*u*u*v*v)+d*(width*v+skew*u*u)+Vector((0,0,hh*(u**.9)+.16*sin(pi*u)+(.33*v*v-.04)*sin(pi*u)+lip))
   p+=Vector([R.gauss(0,.009 if edge else .015) for _ in range(3)])
   w=[2,8,18,48,10] if edge or vein else [39,44,18,4,1]
   if u<.26: w=[1,6,20,52,15]
   if ring==2 and not edge and u>.52:w=[25,40,27,7,1]
   c=R.choices(range(5),w)[0]
   point(p,lo+u*(1.35-ring*.12)+lag+R.uniform(0,.24),c,R.uniform(.003,.009)*(1.05 if edge else 1),.61)
# Short inner filaments with a few pale-gold pinpoints near the heart.
for i in range(17):
 a=2*pi*i/17; height=R.uniform(.35,.80)
 for j in range(47):
  u=j/46; r=.05+.30*u*u
  p=base+Vector((r*cos(a),r*sin(a),height*u))
  point(p,4.64+.58*u+R.random()*.19,5 if u>.84 else R.choice([2,3,3,4]),R.uniform(.003,.010),.31)
# Sparse suspended flecks give foreground/background depth, not a dense backdrop.
for j in range(238):
 a=R.uniform(0,2*pi); r=R.uniform(.25,1.92); z=R.uniform(.42,4.46)
 p=(r*cos(a),r*sin(a)*.76,z)
 point(p,1.1+.62*z+R.random()*1.85,R.choices([0,1,2,3,4],[30,39,19,10,2])[0],R.uniform(.0015,.005),.67,1.25)

# Triangulate the exact two lines into independent glyph shards.
# Every crystal in the bloom is seeded from a triangle on the original letters.
from bisect import bisect_left
from pathlib import Path
typography=bpy.data.collections.new("00 • Opening line and letter shards")
S.collection.children.link(typography)
phrases=("Main to tumhe","pasand nahi na")
fontpath=next((str(p) for p in map(Path,('/usr/share/fonts/truetype/lato/Lato-Regular.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')) if p.is_file()),None)
font=bpy.data.fonts.load(fontpath) if fontpath else bpy.data.fonts[0]
textcoords=[]; tris=[]; weights=[]; deadlines=[]; total=0
m=bpy.data.materials.new("Paper-white lettering");m.use_nodes=True
m.node_tree.nodes.clear();em=m.node_tree.nodes.new("ShaderNodeEmission")
em.inputs[0].default_value=(1,1,1,1)
m.node_tree.links.new(em.outputs[0],m.node_tree.nodes.new("ShaderNodeOutputMaterial").inputs[0])
for f,power in [(1,0),(5,0),(15,1),(216,1)]:
 em.inputs[1].default_value=power;em.inputs[1].keyframe_insert(data_path="default_value",frame=f)
for ln,line in enumerate(phrases):
 curve=bpy.data.curves.new(line,'FONT');curve.body=line;curve.font=font;curve.size=.43;curve.align_x='CENTER';curve.align_y='CENTER';curve.resolution_u=10;curve.space_character=1.12
 t=bpy.data.objects.new(line,curve);typography.objects.link(t)
 bpy.context.view_layer.update()
 mtmp=bpy.data.meshes.new_from_object(t.evaluated_get(bpy.context.evaluated_depsgraph_get()))
 mtmp.calc_loop_triangles()
 def subdiv(a,b,c,depth=0):
  if max((a-b).length,(a-c).length,(b-c).length)<.104 or depth>=4:
   yield a,b,c
  else:
   ab=(a+b)/2;bc=(b+c)/2;ac=(a+c)/2
   yield from subdiv(a,ab,ac,depth+1);yield from subdiv(ab,b,bc,depth+1)
   yield from subdiv(ac,bc,c,depth+1);yield from subdiv(ab,bc,ac,depth+1)
 for tri in mtmp.loop_triangles:
  vv=[Vector((mtmp.vertices[i].co.x,-.23,mtmp.vertices[i].co.y+2.64-ln*.48)) for i in tri.vertices]
  for a,b,c in subdiv(*vv):
   ar=(b-a).cross(c-a).length*.5
   if ar<1e-10:continue
   pos=(a+b+c)/3
   when=2.22 + .32*(.5+.5*sin(2.3*pos.x+.81*ln)) + R.random()*.39 + .12*ln
   n=len(textcoords)
   textcoords.extend((a,b,c));tris.append((n,n+1,n+2));deadlines.append(when)
   total+=ar;weights.append(total)
 bpy.data.meshes.remove(mtmp);bpy.data.objects.remove(t,do_unlink=True)
mesh=bpy.data.meshes.new("Exact letter silhouettes • triangulated")
mesh.from_pydata(textcoords,[],tris);mesh.materials.append(m);mesh.update()
attr=mesh.attributes.new("Release from letter",'FLOAT','FACE');attr.data.foreach_set('value',deadlines)
to=bpy.data.objects.new("Main to tumhe / pasand nahi na • surface shards",mesh);typography.objects.link(to)
ng=bpy.data.node_groups.new("Letter surface holds until each fragment leaves",'GeometryNodeTree')
ng.interface.new_socket(name="Geometry",in_out='INPUT',socket_type='NodeSocketGeometry')
ng.interface.new_socket(name="Geometry",in_out='OUTPUT',socket_type='NodeSocketGeometry')
n=ng.nodes;lnk=ng.links
ni=n.new("NodeGroupInput");ni.location=(-540,115)
clock=n.new("GeometryNodeInputSceneTime");clock.location=(-570,-40)
rel=n.new("GeometryNodeInputNamedAttribute");rel.location=(-570,-210);rel.data_type='FLOAT';rel.inputs['Name'].default_value="Release from letter"
comp=n.new("ShaderNodeMath");comp.operation='GREATER_THAN';comp.location=(-315,-50)
lnk.new(clock.outputs['Seconds'],comp.inputs[0]);lnk.new(rel.outputs['Attribute'],comp.inputs[1])
delete=n.new("GeometryNodeDeleteGeometry");delete.mode='ALL';delete.domain='FACE';delete.location=(-95,115)
black=n.new("ShaderNodeMath");black.operation='LESS_THAN';black.inputs[1].default_value=5.5/24;black.location=(-310,-310)
lnk.new(clock.outputs['Seconds'],black.inputs[0])
hide=n.new("FunctionNodeBooleanMath");hide.operation='OR';hide.location=(-130,-72)
lnk.new(comp.outputs[0],hide.inputs[0]);lnk.new(black.outputs[0],hide.inputs[1])
lnk.new(ni.outputs[0],delete.inputs[0]);lnk.new(hide.outputs[0],delete.inputs['Selection'])
result=n.new("NodeGroupOutput");result.location=(130,115);lnk.new(delete.outputs[0],result.inputs[0]);to.modifiers.new('Fracture the letters','NODES').node_group=ng
seeds=[]
for _ in all_points:
 k=min(len(tris)-1,bisect_left(weights,R.random()*total))
 a,b,c=[textcoords[i] for i in tris[k]]
 r=sqrt(R.random());q=R.random()
 p=a*(1-r)+b*(r*(1-q))+c*(r*q)
 p.y-=R.uniform(0,.035)
 seeds.append((tuple(p),deadlines[k]+R.uniform(-.018,.032)))
seeds.sort(key=lambda s:s[0][0]+R.gauss(0,.3))
points=sorted(all_points,key=lambda p:p[0][0]+R.gauss(0,.46))
all_points=[]
for p,(origin,birth) in zip(points,seeds):
 dst,_,prev,idx,size,_,ph=p
 t=max(0, min(1,(prev-.35)/5.64))
 travel=.92+2.34*t+R.random()*.40
 all_points.append((dst,origin,birth,idx,size*1.07,travel,ph))


sculpture=bpy.data.collections.new("01 • Living point sculpture")
S.collection.children.link(sculpture)
protos=bpy.data.collections.new("02 • Point glyph prototypes")
S.collection.children.link(protos)
def attr_mesh(me, name, typ, vals):
 at=me.attributes.new(name,typ,'POINT')
 if typ=='FLOAT_VECTOR':at.data.foreach_set('vector',[j for a in vals for j in a])
 else:at.data.foreach_set('value',vals)
def make(idx, col, power, tag):
 mat=bpy.data.materials.new(tag);mat.diffuse_color=(*col,1);mat.use_nodes=True
 m=mat.node_tree; m.nodes.clear(); out=m.nodes.new('ShaderNodeOutputMaterial'); em=m.nodes.new('ShaderNodeEmission');em.inputs[0].default_value=(*col,1);em.inputs[1].default_value=power*.76;m.links.new(em.outputs[0],out.inputs[0])
 glyph=bpy.data.meshes.new(tag+" • crystal");
 glyph.from_pydata([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)],[],[(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)])
 glyph.materials.append(mat)
 obj=bpy.data.objects.new(tag+" • crystal",glyph);protos.objects.link(obj);obj.location=(0,0,-19-idx*3)
 pts=[v for v in all_points if v[3]==idx]
 me=bpy.data.meshes.new(tag+" • point coordinates");me.from_pydata([v[0] for v in pts],[],[]);me.update()
 for nm,ty,i in [('Gather from','FLOAT_VECTOR',1),('Birth','FLOAT',2),('Size','FLOAT',4),('Travel time','FLOAT',5),('Phase','FLOAT',6)]:attr_mesh(me,nm,ty,[v[i] for v in pts])
 root=bpy.data.objects.new(tag+" • animated points",me);sculpture.objects.link(root)
 ng=bpy.data.node_groups.new(tag+" | sprout · gather · hold","GeometryNodeTree")
 ng.interface.new_socket(name="Geometry",in_out='INPUT',socket_type='NodeSocketGeometry')
 ng.interface.new_socket(name="Geometry",in_out='OUTPUT',socket_type='NodeSocketGeometry')
 n=ng.nodes; lk=ng.links
 def node(t,l,x,y):
  o=n.new(t);o.label=l;o.location=(x,y);return o
 def arg(a,s):
  if isinstance(a,bpy.types.NodeSocket):lk.new(a,s)
  else:s.default_value=a
 def named(nm,ty,x,y):
  a=node('GeometryNodeInputNamedAttribute',nm,x,y);a.data_type=ty;a.inputs['Name'].default_value=nm;return a.outputs['Attribute']
 def calc(kind,a,b,x,y,label=''):
  c=node('ShaderNodeMath',label or kind,x,y);c.operation=kind;arg(a,c.inputs[0]);arg(b,c.inputs[1]);return c.outputs[0]
 inp=node('NodeGroupInput','Authored flower coordinates',-1000,500)
 t=node('GeometryNodeInputSceneTime','Timeline clock',-1100,260).outputs['Seconds']
 birth=named('Birth','FLOAT',-1100,5)
 dur=named('Travel time','FLOAT',-1100,-180)
 phase=named('Phase','FLOAT',-1000,-400)
 age=calc('SUBTRACT',t,birth,-880,200,'Seconds since birth')
 progress=calc('DIVIDE',age,dur,-675,200,'Normalized gathering')
 # Smooth cubic arrival. Separate rapid size gain from arrival so the moving stream is visible.
 def ramp(s,lo,hi,x,y,title):
  r=node('ShaderNodeMapRange',title,x,y);r.interpolation_type='SMOOTHERSTEP';arg(s,r.inputs['Value']);r.inputs['From Min'].default_value=lo;r.inputs['From Max'].default_value=hi;return r.outputs['Result']
 ease=ramp(progress,0,1,-460,200,'Curved arrival')
 reveal=ramp(progress,0,.45,-460,-180,'Grow the spark')
 pos=node('GeometryNodeInputPosition','Final flower shape',-655,440).outputs[0]
 origin=named('Gather from','FLOAT_VECTOR',-655,625)
 mix=node('ShaderNodeMix','Assemble from suspended dust',-180,420);mix.data_type='VECTOR';arg(ease,mix.inputs[0]);arg(origin,mix.inputs[4]);arg(pos,mix.inputs[5])
 place=node('GeometryNodeSetPosition','Move point toward its surface',60,515);arg(inp.outputs[0],place.inputs['Geometry']);
 drift=node('ShaderNodeVectorMath','Find sideways arc',-408,760);drift.operation='SUBTRACT';arg(origin,drift.inputs[0]);arg(pos,drift.inputs[1])
 arc=node('ShaderNodeVectorMath','Orbit toward the petal',-190,760);arc.operation='CROSS_PRODUCT';arg(drift.outputs[0],arc.inputs[0]);arg((0,.57,.63),arc.inputs[1])
 tmax=calc('MAXIMUM',progress,0,-462,-915)
 tmin=calc('MINIMUM',tmax,1,-260,-915)
 wave=calc('MULTIPLY',calc('SINE',calc('MULTIPLY',tmin,pi,-40,-915),0,180,-915),.39,403,-915)
 swing=node('ShaderNodeVectorMath','Curve decays at contact',35,760);swing.operation='SCALE';arg(arc.outputs[0],swing.inputs[0]);arg(wave,swing.inputs['Scale'])
 curve=node('ShaderNodeVectorMath','Add arc to eased path',270,755);curve.operation='ADD';arg(mix.outputs[1],curve.inputs[0]);arg(swing.outputs[0],curve.inputs[1]);arg(curve.outputs[0],place.inputs['Position'])
 cut=node('GeometryNodeDeleteGeometry','No particles before birth',290,515);cut.domain='POINT';arg(place.outputs[0],cut.inputs[0]);arg(calc('LESS_THAN',age,0,80,245),cut.inputs['Selection'])
 oscill=calc('ADD',calc('MULTIPLY',t,8,-680,-430),calc('MULTIPLY',phase,45,-680,-635),-465,-470)
 flicker=calc('ADD',calc('MULTIPLY',calc('SINE',oscill,0,-270,-470),.18,-60,-470),.94,150,-470,'Subtle independent twinkle')
 scale=calc('MULTIPLY',calc('MULTIPLY',reveal,named('Size','FLOAT',-350,-700),-40,-125),flicker,375,-140)
 oi=node('GeometryNodeObjectInfo','Low-cost emissive 3D crystal',304,137);oi.inputs['Object'].default_value=obj;oi.inputs['As Instance'].default_value=True
 inst=node('GeometryNodeInstanceOnPoints','Facet-sized stars',565,510);arg(cut.outputs[0],inst.inputs['Points']);arg(oi.outputs['Geometry'],inst.inputs['Instance']);arg(scale,inst.inputs['Scale'])
 final=node('NodeGroupOutput','Animated 3D geometry',820,510);lk.new(inst.outputs[0],final.inputs[0])
 root.modifiers.new("Assemble and shimmer",'NODES').node_group=ng
for i,(nm,c,p) in enumerate(pal): make(i,c,p,nm)
cam=bpy.data.objects.new("Camera • gentle arc",bpy.data.cameras.new("Camera • 58 mm"))
S.collection.objects.link(cam);S.camera=cam;cam.data.lens=52;cam.data.clip_end=80
aim=Vector((0,0,2.43))
for fr,a,dist,zh in [(1,0,8.45,2.43),(58,0,8.45,2.43),(139,.10,8.37,2.57),(216,.31,8.25,2.94)]:
 cam.location=(dist*sin(a),-dist*cos(a),zh);cam.rotation_euler=(aim-cam.location).to_track_quat('-Z','Y').to_euler()
 cam.keyframe_insert(data_path='location',frame=fr);cam.keyframe_insert(data_path='rotation_euler',frame=fr)
S.use_nodes=True
nt=S.node_tree;nt.nodes.clear(); rl=nt.nodes.new('CompositorNodeRLayers'); rl.location=(-320,0)
g=nt.nodes.new('CompositorNodeGlare');g.glare_type='FOG_GLOW';g.quality='MEDIUM';g.location=(-50,0)
if g.inputs.get('Threshold'):g.inputs.get('Threshold').default_value=1.10
else:g.threshold=1.10
if g.inputs.get('Strength'):g.inputs.get('Strength').default_value=.7
if hasattr(g,'size'):g.size=7
out=nt.nodes.new('CompositorNodeComposite');out.location=(220,0)
nt.links.new(rl.outputs['Image'],g.inputs[0]);nt.links.new(g.outputs[0],out.inputs[0])
for f,nm in [(1,'Black screen'),(15,'The two lines'),(55,'Letters begin to fracture'),(95,'Stem and leaves'),(145,'Petals collect'),(182,'White bloom')]:S.timeline_markers.new(nm,frame=f)
S.render.image_settings.file_format='PNG'
S.render.image_settings.color_mode='RGB'
S.render.filepath='//frames/frame-'
S.frame_set(178)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath("letters-into-a-white-flower.blend"),compress=True)
print("POINT_COUNT",len(all_points))

