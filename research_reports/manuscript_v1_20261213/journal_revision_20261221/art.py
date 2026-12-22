"""Journal figures. Preserve Figure 8 and all other panels except S3 and S9."""
from pathlib import Path
import re, json, hashlib, shutil
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
M=Path(__file__).resolve().parents[1]
F=M/'figures_v66'; F.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p in (M/'figures_v65').iterdir():
    if p.suffix in ['.png','.svg','.pdf'] and not p.name.startswith(('figS3_','figS9_')):
        shutil.copyfile(p,F/p.name)
        assert sha(p)==sha(F/p.name)
mpl.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'text.hinting':'none','font.size':9,'text.color':'#192733','axes.labelcolor':'#192733','xtick.color':'#343A40','ytick.color':'#343A40'})
ink='#192733';blue='#005792';grey='#484F58';dark='#343A40';line='#657686'
def save(fig,fn):
    fig.canvas.draw()
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text() and t.get_window_extent().width:
            box=t.get_window_extent()
            assert box.x0>=-1 and box.x1<=fig.bbox.width+1 and box.y0>=-1 and box.y1<=fig.bbox.height+1,(t.get_text(),box)
    fig.savefig(F/(fn+'.pdf'),metadata={'CreationDate':None,'Title':fn})
    fig.savefig(F/(fn+'.png'),dpi=400)
    plt.close(fig)
def screen(name):
    body=(M/name).read_text(encoding='utf8')
    at=body.index('. Exploratory architecture screening on HMP2')
    lines=[l for l in body[at:].split('\n\n')[1].splitlines() if l.startswith('|')][2:]
    assert len(lines)==11
    return [[x.strip() for x in l.strip('|').split('|')] for l in lines]
rows=screen('supplement_v54.md')
assert rows==screen('supplement_nc_v9.md')
f,ax=plt.subplots(figsize=(7.35,4.0));f.subplots_adjust(left=.398,right=.761,bottom=.172,top=.875)
ax.set_xlim(.885,1.96);ax.set_ylim(-.6,10.6);ax.set_xscale('log')
ticks=[.9,1,1.1,1.25,1.5,1.75]
ax.set_xticks(ticks,[f'{v:g}' for v in ticks]);ax.minorticks_off();ax.set_yticks([])
ax.tick_params(axis='x',labelsize=9,length=3)
ax.axvline(1,ls=(0,(4,3)),lw=1.05,color=dark)
for x in ticks:
    if x!=1:ax.axvline(x,lw=.55,color='#D8DFE4',zorder=0)
for k,lab in enumerate(('Architecture','Error relative to History Mean','Ratio (95% CI)')):
    f.text([.380,.58,.79][k],.945,lab,ha=['right','center','left'][k],va='center',fontsize=9.3,weight='bold')
f.add_artist(plt.Line2D([.012,.994],[.90,.90],transform=f.transFigure,color=ink,lw=.95))
for i,(lab,stat,_,status) in enumerate(rows):
    v,a,b=map(float,re.findall(r'\d\.\d+',stat))
    assert 0<a<=v<=b and f'{v:.3f} ({a:.3f}–{b:.3f})'==stat
    main=status=='Main analyses'; y=10-i
    ax.text(-.05,y,lab,ha='right',va='center',fontsize=9.05,weight='bold' if main else 'normal',transform=ax.get_yaxis_transform(),color=ink if main else dark)
    ax.text(1.08,y,stat,va='center',fontsize=9.05,transform=ax.get_yaxis_transform(),color=ink)
    ax.plot([a,b],[y,y],color=grey,lw=1.45,solid_capstyle='round',zorder=3)
    ax.plot(v,y,marker='D' if main else 'o',ms=6 if main else 4.9,mfc='#FFCC00' if main else grey,mec='#725600' if main else grey,mew=.95,zorder=4)
for key in ['top','right','left']:ax.spines[key].set_visible(False)
ax.spines['bottom'].set_color(grey)
ax.set_xlabel('Error ratio (log scale)',fontsize=9.2,labelpad=4)
f.text(.5,.028,'Gold diamonds mark the two selected architectures. Ratios below 1 favor the neural network.',ha='center',fontsize=8.8,color=dark)
save(f,'figS3_screening')
data=json.loads((M/'corpus_counts_20261220/count_corpus_out.json').read_text(encoding='utf8'))
a=data['cache_pool']
assert (data['cmd_stool_all']['studies'],a['studies'],a['studies_with_eligible'],a['owners'],a['categories']['eligible >=2 dated days'])==(86,84,25,14663,1709)
assert 86==84+2 and 84==25+59 and 1536+173==1709 and 210+213==423 and 213+719==932 and 792+140==932 and 231+29+1==261 and 152+1==153
W,H=420,572
f=plt.figure(figsize=(W/72,H/72),dpi=144);ax=f.add_axes([0,0,1,1]);ax.set_xlim(0,W);ax.set_ylim(H,0);ax.axis('off')
labels=[]
def text(x,y,s,size=9,bold=False,col=ink,align='center',limit=410):
    obj=ax.text(x,y,s,fontsize=size,fontweight='bold' if bold else 'normal',ha=align,va='center',color=col,linespacing=1.18)
    labels.append((obj,limit))
def edge(x,y,u,v,c=line,w=.82):
    ax.plot((x,u),(y,v),color=c,lw=w,solid_capstyle='butt')
def arrow(x,y,u,v,c=line):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',lw=.84,color=c,mutation_scale=7.6,shrinkA=0,shrinkB=0))
def section(y,letter,title):
    text(3,y,letter,12,True,blue,'left');text(19,y,title,11.15,True,ink,'left',394);edge(3,y+10,417,y+10,ink,1.45)
def box(x,y,w,h,lines,mode='normal'):
    bg,fg,ec,lw={'normal':('white',ink,'#748697',.72),'source':('#EAF2F9',ink,blue,1),'fit':(blue,'white',blue,1),'eval':('white',ink,ink,1.45),'ext':('white',blue,blue,1.45)}[mode]
    ax.add_patch(Rectangle((x,y),w,h,facecolor=bg,edgecolor=ec,linewidth=lw))
    for j,s in enumerate(lines):
        text(x+w/2,y+h/2+(j-(len(lines)-1)*.5)*12,s,9.35 if j==0 else 8.65,j==0,fg,limit=w-4)
section(9,'a','Three uses of the curatedMetagenomicData (cMD) collection')
box(3,26,414,23,['86 studies with stool samples in cMD'],'source')
xs=[3,145,287];centers=[x+65 for x in xs]
edge(210,49,210,57);edge(68,57,352,57)
for c in centers:arrow(c,57,c,67)
for j,lines in enumerate([['84 other studies','14,663 participants¹'],['HMP2','130 participants'],['HallAB','32 participants']]):
    box(xs[j],67,130,33,lines)
    arrow(centers[j],100,centers[j],112)
for j,lines in enumerate([['25 studies eligible','≥2 dated sampling days','per participant'],['107 met visit criteria','≥2 days by day 56','≥1 day after day 56'],['31 with consistent labels','30 with follow-up','after day 56']]):
    box(xs[j],112,130,45,lines)
    arrow(centers[j],157,centers[j],170)
for j,(lines,mode) in enumerate([(['Pretraining · 1,709','1,536 for fitting','173 for validation'],'fit'),(['Forecasting · 107','Model fitting and','internal evaluation'],'eval'),(['External validation · 30','Two history visits each','188 target visits'],'ext')]):
    box(xs[j],170,130,46,lines,mode)
text(68,231,'Pretrain encoder',9,True,blue,limit=115)
text(210,231,'Fine-tune in HMP2',9,True,ink,limit=116)
text(352,231,'Apply without refitting',9,True,blue,limit=120)
arrow(113,231,154,231,blue);arrow(266,231,296,231,blue)
text(210,247,'¹ Count in the processed data. HMP2 and HallAB were excluded from the 84 studies.',8.6,False,dark)
section(266,'b','MSK  /  Different patients from one transplant cohort')
box(3,283,414,32,['1,870 patients screened     →     1,229 retained','First transplant recorded, samples on days −30 to 84 and before any second transplant'])
edge(210,315,210,322);edge(101,322,319,322)
for x in (101,319):arrow(x,322,x,332)
box(3,332,196,31,['423 eligible for forecasting','≥2 days by day 28 and ≥1 day thereafter'])
box(221,332,196,31,['806 ineligible for forecasting','87 had only one sampling day'])
arrow(49,363,49,401);edge(151,363,151,371);edge(319,363,319,371)
text(151,377,'213 remaining',8.8,True,blue);text(319,377,'719 with ≥2 days',8.8,True,blue)
edge(151,384,151,390,blue);edge(151,390,319,390,blue);arrow(319,384,319,401,blue)
box(3,401,196,32,['Forecasting · 210','Selected at random from the 423'],'eval')
box(221,401,196,32,['Pretraining · 932','792 for fitting and 140 for validation'],'fit')
section(451,'c','Feature selection in the pretraining fit sets')
text(210,472,'Count each participant once. Retain taxa detected in ≥10% of participants.',9.2,True)
edge(210,483,210,547)
for x,title,base,s1,s2,total in [(101,'HMP2 · 1,536 participants','1,674 species across cMD tables','231 species retained individually','548 rare species → 29 genus pools','261 features, including one residual'),(319,'MSK · 792 patients','17,865 sequence variants → 417 columns','152 genera retained individually','257 rare genera + 8 other entries → residual','153 features, including one residual')]:
    text(x,488,title,9.65,True,blue,limit=195);text(x,501,base,8.65,limit=198);text(x,514,s1,8.75,limit=198);text(x,526,s2,8.5,limit=198)
    edge(x-98,534,x+98,534);text(x,543,total,9.05,True,ink,limit=198)
text(210,563,'HallAB used the HMP2 feature map and transformation parameters without refitting.',8.9,True,blue)
f.canvas.draw()
for obj,limit in labels:assert obj.get_window_extent().width/2<=limit,(obj.get_text(),obj.get_window_extent().width/2,limit)
save(f,'figS9_cohort_feature_flow')

