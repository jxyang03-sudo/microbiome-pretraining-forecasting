"""Rebuild the candidate figure from manuscript v53 and Additional file 4.
Run with the figures-v1 interpreter, passing an empty --out directory.
No patient data, network access, or manuscript build required.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib import font_manager
import itertools

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
out = parser.parse_args().out
out.mkdir(exist_ok=True, parents=True)
stem = "cohort_feature_flow"
files = [out / (stem + ext) for ext in (".pdf", ".png")] + [out / "palette_comparison.png"]
if any(f.exists() for f in files):
    raise FileExistsError("Choose a new output directory.")

assert 130 == 107 + 23 and 84 == 59 + 25 and 1709 == 1536 + 173
assert 1229 == 423 + 806 and 423 == 210 + 213 and 806 == 719 + 87
assert 213 + 719 == 932 == 792 + 140
assert 1674 == 231 + 548 + 895 and 261 == 231 + 29 + 1
assert 417 == 416 + 1 == 152 + 257 + 8 and 153 == 152 + 1
font_manager.findfont("Arial", fallback_to_default=False)
matplotlib.rcParams.update({"font.family":"Arial", "pdf.fonttype":42,
                             "text.hinting":"none", "axes.unicode_minus":True})
W, H = 370.8, 492
ink, blue, edge, hair = "#172532", "#005792", "#455666", "#8997A0"
fig = plt.figure(figsize=(W/72,H/72), dpi=144)
ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
ax.set_axis_off()
texts = []
def label(x,y,s,sz=8.4,bold=False,c=ink,a="center",limit=None):
    obj=ax.text(x,y,s,ha=a,va="center",fontsize=sz,color=c,
                weight="bold" if bold else "normal",linespacing=1.17)
    texts.append((obj,limit))
def line(points,c=edge,lw=.8):
    ax.plot(*zip(*points),lw=lw,color=c,solid_capstyle="butt",solid_joinstyle="miter")
def rect(x,y,w,h,stroke=hair,fill="white",lw=.65):
    ax.add_patch(Rectangle((x,y),w,h,linewidth=lw,edgecolor=stroke,facecolor=fill))
def down(x,y,t,c=edge):
    line([(x,y),(x,t-3.2)],c)
    ax.add_patch(Polygon([(x-2.25,t-4.4),(x+2.25,t-4.4),(x,t)],color=c,lw=0))
def across(x,x2,y):
    line([(x,y),(x2-3,y)])
    ax.add_patch(Polygon([(x2-4,y-2.1),(x2-4,y+2.1),(x2,y)],color=edge,lw=0))
def section(y,letter,title):
    label(3,y,letter,11.7,True,blue,"left")
    label(18,y,title,10.9,True,ink,"left")
    line([(3,y+10),(367.8,y+10)],ink,1.05)
L,R = 91,279.8
def step(x,y,first,second):
    rect(x-88,y,176,30)
    label(x,y+9.5,first,9.1,True,limit=168)
    label(x,y+21,second,8.25,limit=168)
def ends(y,n,desc,m,split):
    rect(3,y,176,35,ink,"white",1.1)
    label(L,y+11,f"Forecasting cohort  ·  {n}",10,True,limit=168)
    label(L,y+24.5,desc,8.4,limit=168)
    rect(191.8,y,176,35,blue,blue)
    label(R,y+11,f"Pretraining corpus  ·  {m}",10,True,"white",limit=168)
    label(R,y+24.5,split,8.4,False,"white",limit=168)

section(9,"a","HMP2   /   Participants from separate studies")
step(L,26,"130 HMP2 participants","1,628 profiles merged into 1,576 visits")
step(R,26,"14,663 participants","84 other studies in cMD")
for x in (L,R):down(x,56,68)
step(L,68,"Forecasting eligibility","≥2 sampling days by day 56, ≥1 later")
step(R,68,"≥2 dated sampling days per person","25 studies contributed participants")
for x in (L,R):down(x,98,110)
ends(110,"107","1,547 visits","1,709","1,536 for fitting  ·  173 for validation")

section(165,"b","MSK   /   Different patients from one study")
rect(3,182,364.8,32)
label(185.4,192.3,"1,870 patients screened    →    1,229 retained",9.8,True)
label(185.4,205,"Transplant record and samples on days −30 to 84, before any second transplant",8.4)
line([(185.4,214),(185.4,221)])
line([(L,221),(R,221)])
for x in (L,R):down(x,221,230)
step(L,230,"423 eligible for forecasting","≥2 sampling days by day 28, ≥1 later")
step(R,230,"806 ineligible for forecasting","87 with only one sampling day excluded")
down(45,260,295)

line([(133,260),(133,267)],blue)
line([(133,281),(133,286),(279.8,286)],blue)
line([(279.8,260),(279.8,267)],blue)
line([(279.8,281),(279.8,286)],blue)
down(225,286,295,blue)
label(133,274.5,"213 remaining",8.3,True,blue)
label(R,274.5,"719 with ≥2 sampling days",8.3,True,blue)
ends(295,"210","Selected at random from the 423","932","792 for fitting  ·  140 for validation")

section(350,"c","Feature selection in the pretraining fit sets")
label(3,373,"Retain taxa detected in ≥10% of participants. Count each person once across visits.",8.9,True,ink,"left",364)
line([(185.4,387),(185.4,483)],hair,.65)
for x,name,n,raw,total in [(L,"HMP2","1,536","1,674 species across cMD tables",261),
                            (R,"MSK","792","17,865 ASVs grouped into 417 columns",153)]:
    label(x,392,f"{name}   ·   {n} participants",9.8,True,blue)
    label(x,406,raw,8.5,limit=172)
    line([(x-85,415),(x+85,415)],hair,.6)
    line([(x-85,463),(x+85,463)],ink,.8)
    label(x,476,f"{total} model features",11.5,True)
def tally(x,y,s,t):
    if x==L: x-=8
    label(x-12,y,s,8.3,False,ink,"right",69)
    across(x-7,x+6,y)
    label(x+11,y,t,8.3,True,ink,"left",85)
tally(L,425,"231 at ≥10%","231 species")
tally(L,439,"548 rare species","29 genus-level pools")
tally(L,453,"895 remaining","1 “other”")
tally(R,425,"152 at ≥10%","152 genera")
label(R-12,439,"257 rare genera",8.3,False,ink,"right")
label(R-12,453,"+ 8 unusable entries",8.3,False,ink,"right")
line([(R-9,437),(R-6,437),(R-6,454),(R-9,454)])
across(R-6,R+6,446)
label(R+11,446,"1 “other”",8.3,True,ink,"left")

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
boxes=[]
for obj,limit in texts:
    b=obj.get_window_extent(renderer).transformed(ax.transData.inverted())
    assert b.xmin>=1 and b.xmax<=W-1 and b.ymin>=0 and b.ymax<=H,(obj.get_text(),b)
    if limit: assert b.width<=limit,(obj.get_text(),b.width,limit)
    boxes.append((obj.get_text(),b))
for (s,b),(t,d) in itertools.combinations(boxes,2):
    assert not b.overlaps(d),(s,t)
print("Checked",len(texts),"text boxes. Smallest type",min(o.get_fontsize() for o,_ in texts))
fig.savefig(files[0],metadata={"Title":"Cohort selection and microbial feature construction",
                              "Creator":"Matplotlib","CreationDate":None})
fig.savefig(files[1],dpi=400)
plt.close(fig)

# Author-facing style key only. No example study results are plotted.
fig = plt.figure(figsize=(W/72,202/72),dpi=144)
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(202,0))
ax.set_axis_off()
texts=[]
label(4,11,"Series",9.5,True,ink,"left")
for x,t in [(140,"v59"),(219,"Proposed"),(294,"Grayscale")]:
    label(x,11,t,9.5,True)
line([(4,22),(366,22)])
series=[
("B   Forecasting (P2)","1A9850","00855A","s","-"),
("B   Masked (P1)","D01C8B","A70070","v","-."),
("A   With history","E66100","D35700","o","-"),
("A   Single visit","5E3C99","490080","^","--"),
("Scratch","1A1A1A","151515","D","-"),
("Linear reference","B9B9B9","684000","x","--"),
("History Mean","B9B9B9","684000",None,":")]
def gray(h):
    v=[n/255 for n in bytes.fromhex(h)]
    y=sum(a*((n+.055)/1.055)**2.4 if n>.04045 else a*n/12.92
          for a,n in zip((.2126,.7152,.0722),v))
    return ("%02x"%round(255*(1.055*y**(1/2.4)-.055)))*3
for i,(name,old,new,marker,style) in enumerate(series):
    y=36+23*i
    label(4,y,name,8.4,False,ink,"left")
    for j,(x,h) in enumerate([(140,old),(219,new),(294,gray(new))]):
        mk=marker
        co="#"+h
        ax.plot([x-26,x+26],[y,y],ls=style,c=co,lw=1.25 if i!=5 else 1.05)
        if mk:
            ax.plot(x,y,marker=mk,ls="none",ms=5.2 if i!=5 else 4.7,
                    mfc="white" if (j and i in (1,3)) else co,
                    mec=co if (j and i in (1,3)) or i==5 else "white",
                    mew=1.1 if (j and i in (1,3)) or i==5 else .55)
    label(366,y,"#"+new,8.2,False,ink,"right")
line([(4,186),(366,186)],hair,.6)
label(4,195,"Line and marker samples only. Grayscale shows the proposed colors.",8,False,ink,"left")
fig.savefig(files[2],dpi=240)
plt.close(fig)
