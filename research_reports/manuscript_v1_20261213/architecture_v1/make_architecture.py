"""Scientific schematics, downstream implementations, paper 1.
Use the existing figures-v1 interpreter with --out pointing to a new directory.
All days and features drawn here are illustrative. No data files are read.
"""
import argparse
import math
from pathlib import Path
from itertools import combinations
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, PathPatch
from matplotlib.path import Path as PlotPath

cli=argparse.ArgumentParser()
cli.add_argument("--out",type=Path,required=True)
out=cli.parse_args().out
out.mkdir(parents=True,exist_ok=True)
names=("figS6_hyperimts","figS7_tpatchgnn")
if any((out/(n+ext)).exists() for n in names for ext in (".pdf",".png",".svg")):
    raise FileExistsError("Select a new directory.")
font_manager.findfont("Arial",fallback_to_default=False)
mpl.rcParams.update({"font.family":"Arial","pdf.fonttype":42,"svg.fonttype":"none",
                     "text.hinting":"none","mathtext.fontset":"dejavusans",
                     "svg.hashsalt":"architecture-01"})
W,H=370.8,486
ink,body,time,feat,rule="#11263B","#243B4F","#005CA9","#BD4B00","#8594A1"
days=(-26,-19,-8,7,18,26)
queries=(40,70)
ygrid=[94,114,134]
left,pw=57,38
def day(d): return left+(d+30)*pw/15
def text(x,y,s,size=8.6,b=False,c=ink,a="left",limit=None):
    obj=ax.text(x,y,s,ha=a,va="center",color=c,fontsize=size,
                fontweight="bold" if b else "normal",linespacing=1.18,zorder=8)
    labels.append((obj,limit))
def line(pts,c=body,lw=.8,ls="-",z=1):
    ax.plot(*zip(*pts),color=c,lw=lw,ls=ls,zorder=z,solid_capstyle="round",
            solid_joinstyle="round")
def box(x,y,w,h,c=ink,fill="white",lw=.8,r=0,ls="-",z=2):
    kwargs=dict(edgecolor=c,facecolor=fill,linewidth=lw,linestyle=ls,zorder=z)
    if r:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",**kwargs))
    else: ax.add_patch(Rectangle((x,y),w,h,**kwargs))
def dot(x,y,r=3,c=ink,fill=None,lw=.9,z=5):
    ax.add_patch(Circle((x,y),r,facecolor=fill or c,edgecolor=c,lw=lw,zorder=z))
def diamond(x,y,r=4,c=ink,fill="white",lw=1.2):
    ax.add_patch(Polygon([(x-r,y),(x,y-r),(x+r,y),(x,y+r)],edgecolor=c,
                         facecolor=fill,lw=lw,joinstyle="round",zorder=5))
def tip(x,y,u,v,c=ink,k=3.5):
    q=math.hypot(u,v)
    u,v=u*k/q,v*k/q
    ax.add_patch(Polygon([(x,y),(x-u+.51*v,y-v-.51*u),(x-u-.51*v,y-v+.51*u)],
                          edgecolor="none",facecolor=c,zorder=4))
def arrow(x,y,xx,yy,c=ink,lw=.85,k=3.7):
    q=math.hypot(xx-x,yy-y)
    line([(x,y),(xx-(xx-x)*k*.6/q,yy-(yy-y)*k*.6/q)],c,lw,z=3)
    tip(xx,yy,xx-x,yy-y,c,k)
def section(y,t,s):
    text(4,y,t,11.4,True,time)
    text(18,y,s,10.5,True)
    line([(4,y+10),(366,y+10)],ink,1.0)
def vector(x,y,w=23,h=8,c=time,n=4):
    box(x,y-h/2,w,h,c,lw=1)
    for i in range(n):
        if i%3==0: box(x+w*i/n,y-h/2,w/n,h,c,c,.3,z=3)
        if i: line([(x+w*i/n,y-h/2),(x+w*i/n,y+h/2)],c,.6,z=4)
def cap(x1,x2,y,title,c=ink):
    line([(x1,y+3),(x1,y),(x2,y),(x2,y+3)],c,.9)
    text((x1+x2)/2,y-7,title,8.4,True,c,"center")
def canvas(is_hyper):
    global fig,ax,labels
    fig=plt.figure(figsize=(W/72,H/72),dpi=144)
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.set_axis_off()
    labels=[]
    text(4,12,"HyperIMTS" if is_hyper else "t-PatchGNN",15.2,True)
    text(366,13,"Query nodes enter the encoder" if is_hyper else
         "Query times enter the forecasting head",9.3,True,time,"right")
    section(37,"a","One patient’s hypergraph" if is_hyper else "One patient’s time patches")
    cap(left,day(28),66,"History through day 28")
    cap(day(28)+5,361,66,"Query days",time)
    text(4,77,"Day",8.1,True)
    for d in days+queries:
        text(day(d),77,str(d).replace("-","−"),8.1,d in queries,
             time if d in queries else ink,"center")
    for j,y in enumerate(ygrid):
        text(4,y,f"Feature {j+1}",8.55,j==1,feat if j==1 else ink)
    if is_hyper:
        # Show the two hyperedges that meet at the chosen query node.
        box(day(40)-8,85,16,58,time,"none",1.45,7.9)
        box(day(-26)-8,106.5,day(70)-day(-26)+16,15,feat,"none",1.45,7.4,(0,(4,1.6)))
        for d in queries:
            for y in ygrid: diamond(day(d),y,4.25,ink)
        dot(day(40),114,1.45,ink,lw=.3,z=6)
        dot(9,155,2.9)
        text(17,155,"Observed cell",8.2)
        diamond(95,155,4)
        text(104,155,"Query node",8.2)
        box(169,149,7,12,time,"none",1.2,3)
        text(181,155,"Same time",8.2)
        box(247,151.5,16,7,feat,"none",1.2,3,(0,(3,1)))
        text(268,155,"Same feature",8.2)
    else:
        # Empty patches still occupy positions in the Transformer.
        for k in range(8):
            x=left+k*pw
            box(x,85,pw,58,body,"white",.6,z=1)
            if k>=4:
                for i in range(-50,38,7):
                    m=max(0,-i)
                    n=min(58,pw-i)
                    if n>m:
                        line([(x+i+m,143-m),(x+i+n,143-n)],rule,.4,z=2)
            text(x+pw/2,154,str(k+1),8.15,True,body,"center")
        text(4,154,"Patch",8.1,True)
        line([(day(28),84),(day(28),144)],ink,1.0,(0,(2,1.6)),3)
    for d in days:
        for y in ygrid: dot(day(d),y,2.75)
    if is_hyper:
        text(4,169,"Each query node has a target indicator and no measured value.",8.55,False,body)
    else:
        text(4,169,"Each patch spans 15 days in MSK. Hatched patches contain no observations.",8.55,False,body)
    section(190,"b","Hypergraph encoder" if is_hyper else "Patch and graph encoder")
    text(366,190,"Two rounds of updates" if is_hyper else "Transformer and graph convolution",
         8.2,False,body,"right")
    for y in (244,290,336):
        line([(131,y),(366,y)],rule,.48)
        arrow(65,y-5,65,y+5,body,.85,3.4)
def step(y,title,description):
    text(131,y-10,title,9.3,True,ink,limit=235)
    text(131,y+6.5,description,8.45,False,body,limit=235)
def hyper():
    canvas(True)
    step(221,"Embed cells, times and features",
         "Encode the value and target indicator. Initialize each\nhyperedge from its time or feature identity.")
    for y,c in [(211,ink),(221,time),(231,feat)]:
        if c==ink:
            dot(20,y,2.6);diamond(32,y,3.3)
        elif c==time: box(22,y-4,7,8,time,"none",1,3)
        else:box(17,y-3,17,6,feat,"none",1,3,(0,(3,1)))
        arrow(41,y,71,y,c)
        vector(78,y,32,6.4,c,6)
    step(267,"Update time and feature hyperedges",
         "Each hyperedge attends to its member nodes,\nincluding query nodes, in both layers.")
    for col,c in [(34,time),(96,feat)]:
        for x in (col-16,col,col+16):
            if x>col: diamond(x,256,3.2)
            else: dot(x,256,2.5)
            arrow(x,261,col+(x-col)*.4,271,c,.8,3.1)
        vector(col-12,277,24,6.5,c)
    step(313,"Update nodes within the patient",
         "Each node attends to all nodes of this patient and\ncombines the result with its two hyperedge states.")
    # Show the inputs of one example query node, rather than every attention pair.
    for i in range(5):
        x=19+i*23
        if i>2: diamond(x,303,3.4)
        else: dot(x,303,2.85)
        line([(x,303),(65,322)],ink,.8)
    diamond(65,322,4.3)
    dot(65,322,1.35,ink,lw=.3,z=6)
    line([(71,322),(119,322),(119,267),(115,267)],body,.8)
    tip(112,267,-1,0,body,3.8)
    step(359,"Connect features in the second layer",
         "Variable hyperedges also attend to one another\nafter the second node update.")
    for x in (22,65,108):
        vector(x-10,360,20,8,feat)
    for x in (33,76):
        arrow(x,358,x+20,358,feat,.9,3)
        arrow(x+20,362,x,362,feat,.9,3)
    p=PlotPath([(22,354),(22,340),(108,340),(108,354)],[1,4,4,4])
    ax.add_patch(PathPatch(p,edgecolor=feat,lw=.9,facecolor="none"))
    tip(108,355,0,1,feat,3)
    head(True)
def patches():
    canvas(False)
    step(221,"Pool visits within each patch",
         "For each feature, weight observations by value and\ntime. Flag whether the patch has any observations.")
    for j in range(4):
        x=17+j*26
        for dx in ([-4,4] if j in (0,3) else [0]): dot(x+dx,210,2.4)
        arrow(x,215,x,223,time,.9,3)
        vector(x-8,229,16,7,time)
    step(267,"Connect patches over time",
         "A Transformer relates all eight patch vectors for\neach feature, including those of empty patches.")
    for i in range(8):
        x=16+i*14
        line([(x,257),(16+14*4,277)],time,.8)
        box(x-4,253.7,8,6.6,time,"white",1)
        box(x-4,273.7,8,6.6,time,time if i==4 else "white",1)
    step(313,"Connect features within each patch",
         "Patch states adjust the learned feature graph.\nOne graph convolution mixes feature information.")
    for k,x in enumerate((26,65,104)):
        a=(x,301);b=(x-11,322);d=(x+11,322)
        for (u,v),lw in zip([(a,b),(b,d),(d,a)],[(1.9,.6,1.1),(.6,1.1,1.9),(1.1,1.9,.6)][k]):
            dx,dy=v[0]-u[0],v[1]-u[1]
            norm=math.hypot(dx,dy)
            arrow(*u,v[0]-4*dx/norm,v[1]-4*dy/norm,feat,lw,3.8)
        for xy in (a,b,d): dot(*xy,3.1,feat,"white",1.25)
    step(359,"Combine patches for each feature",
         "Concatenate the patch vectors and project them\nto one 64-dimensional feature representation.")
    for i in range(8):box(13+13*i,346,12,6,time,"white",.9)
    arrow(65,354,65,362,ink,.9,3.2)
    vector(43,368,44,7,feat,8)
    head(False)
def head(hyper):
    section(391,"c","Forecast for feature 2 on day 40")
    items=[("Query node",ink,64),("Day 40 hyperedge",time,64),("Feature 2 hyperedge",feat,64)] if hyper else [
          ("Feature 2 representation",feat,64),("Day 40 embedding",time,10)]
    yy=[416,435,454] if hyper else [424,446]
    for (label,c,n),y in zip(items,yy):
        text(4,y,label,8.45,True,c,limit=107)
        vector(114,y,27 if n==64 else 13,8,c,5 if n==64 else 2)
        text(156,y,str(n),8.4,True,c,"center")
    line([(167,yy[0]-5),(171,yy[0]-5),(171,yy[-1]+5),(167,yy[-1]+5)],ink,.95)
    arrow(171,435,203,435)
    text(187,427,"192" if hyper else "74",8.7,True,ink,"center")
    box(207,418,76,34,ink,"white",1.1,3)
    text(245,430,"Linear layer" if hyper else "MLP",9.15,True,ink,"center")
    text(245,442,"192 → 1" if hyper else "74 → 64 → 64 → 1",8,False,ink,"center")
    arrow(287,435,305,435)
    text(336,429,r"$\hat{z}_{i2}(40)$",10.5,False,ink,"center")
    text(336,444,"Forecast",8.3,True,ink,"center")
    line([(4,468),(366,468)],ink,.8)
    text(4,478,"The model predicts all features at all query times together, on the standardized scale.",
         8.1,False,body,limit=362)
def export(name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    bounds=[]
    for obj,limit in labels:
        bb=obj.get_window_extent(renderer).transformed(ax.transData.inverted())
        if bb.xmin<1 or bb.xmax>W-1 or bb.ymin<0 or bb.ymax>H or (limit and bb.width>limit):
            raise ValueError((obj.get_text(),bb,limit))
        bounds.append((obj.get_text(),bb))
    for (s,b),(t,d) in combinations(bounds,2):
        if b.overlaps(d):raise ValueError(("Overlapping text",s,t))
    print(name,len(labels),"text boxes, min size",min(i.get_fontsize() for i,_ in labels))
    fig.savefig(out/(name+".pdf"),metadata={"CreationDate":None,"Title":"HyperIMTS" if name==names[0] else "t-PatchGNN"})
    fig.savefig(out/(name+".png"),dpi=400)
    fig.savefig(out/(name+".svg"),metadata={"Date":None})
    plt.close(fig)
for render,name in zip((hyper,patches),names):
    render()
    export(name)
