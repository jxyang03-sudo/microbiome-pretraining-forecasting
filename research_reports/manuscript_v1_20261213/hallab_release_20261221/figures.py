from pathlib import Path
import json,shutil,re
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch,Polygon
from matplotlib.lines import Line2D
import numpy as np
M=Path(__file__).resolve().parents[1]
dest=M/'figures_v65'; dest.mkdir(exist_ok=True)
for p in (M/'figures_v64').iterdir():
    if p.suffix in ('.png','.pdf','.svg') and not p.name.startswith(('fig1_','figS9_')):shutil.copyfile(p,dest/p.name)
shutil.copyfile(M/'latex_v56/additional_file_1/figS5.pdf',dest/'figS5_screening.pdf')
D=json.loads((M/'../paper1_hall_test_v1_20261221/summary.json').read_text())
mpl.rcParams.update({'font.family':'Arial','font.size':8.4,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'text.hinting':'none'})
navy='#172532';blue='#005792';mid='#455666';border='#8295A3'
def save(f,name):
    f.savefig(dest/(name+'.pdf'),metadata={'CreationDate':None,'Title':name})
    f.savefig(dest/(name+'.png'),dpi=400)
    plt.close(f)
# Preserve the archived cohort and feature counts; add a separate flow, never a branch of the training pool.
src=(M/'flowchart_v1/make_flowchart.py').read_text(encoding='utf8')
src=src[:src.index('parser =')]+'''out=dest
files=[out/('figS9_cohort_feature_flow'+e) for e in ('.pdf','.png')]
'''+src[src.index('assert 130'):]
src=src.split('# Author-facing')[0].replace('370.8, 492','370.8, 590')
i=src.index('section(350');j=src.index('fig.canvas.draw()')
new=r'''section(350,"c","HallAB   /   External validation of HMP2 models")
for x,num,desc in [(3,"32 participants","Original cohort"),(133,"31 retained","Consistent labels"),(263,"30 eligible","Follow-up after day 56")]:
    rect(x,369,104,32,ink if x==263 else hair)
    label(x+52,379,num,9,True,limit=101)
    label(x+52,391,desc,8.1,limit=101)
for x in (107,237):across(x,x+26,385)
label(185.4,414,"Two history visits per participant on days 0–56   /   188 target visits in total",8.7,True,blue)
'''
src=src[:i]+new+re.sub(r'\b(3[5-9]\d|4\d\d)\b',lambda m:str(int(m[0])+84) if int(m[0]) not in (364,417) else m[0],src[i:j].replace('350,"c"','350,"d"').replace('364)','WIDTHMAX)')).replace('WIDTHMAX','364')+'''label(185.4,580,"HallAB used the 261 HMP2 features without refitting.",8.8,True,blue)
'''+src[j:]
src=src.replace('HMP2   /   Participants from separate studies','HMP2   /   Participants from separate studies')
exec(src,{'dest':dest})
# Design diagram
W,H=371,508
f=plt.figure(figsize=(W/72,H/72),dpi=150);ax=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0));ax.axis('off')
txt=[]
def t(x,y,s,sz=8.2,b=False,col=navy,ha='left',limit=None):
    txt.append((ax.text(x,y,s,fontsize=sz,weight='bold' if b else 'normal',color=col,ha=ha,va='center',linespacing=1.22),limit))
def box(x,y,w,h,c=border,face='white',lw=.7,ls='-'):ax.add_patch(Rectangle((x,y),w,h,ec=c,fc=face,lw=lw,ls=ls))
def ln(x,y,u,v,c=mid,w=.7,ls='-'):ax.plot([x,u],[y,v],color=c,lw=w,ls=ls)
def arr(x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7,linewidth=.8,color=mid,shrinkA=0,shrinkB=0))
def head(y,a,title):
    t(3,y,a,11.3,True,blue);t(18,y,title,10.5,True);ln(3,y+9,368,y+9,navy,1)
head(9,'a','Training and evaluation')
for x,w,title,body in [(3,113,'Pretraining data','HMP2   1,709 people\\nfrom 25 other studies\\nMSK   932 other people\\nfrom the same study'),(129,100,'Train encoder','HyperIMTS or\\nt-PatchGNN\\nTwo comparisons\\n(see panel b)'),(242,126,'Fine-tune','Encoder + new head\\nHMP2   8–64 patients\\nMSK   8–128 patients\\nper training fold')]:
    box(x,26,w,67);t(x+6,36,title,9.25,True,blue);t(x+6,65,body.replace('\\n','\n'),8.35,limit=w-10)
arr(116,60,129,60);arr(229,60,242,60)
t(4,106,'Scratch skips pretraining and starts at random.',8.35,True)
ln(233,106,256,106);arr(256,106,256,93)
ln(305,93,305,119);ln(91,119,305,119)
for x,title,body in [(3,'Internal evaluation','HMP2   107 participants\\nMSK   210 participants'),(192,'External validation','HallAB   30 participants\\nHMP2 models only, no refitting')]:
    arr(x+88,119,x+88,130);box(x,130,176,42,blue,'#F2F7FA');t(x+88,140,title,9.3,True,blue,'center');t(x+88,158,body.replace('\\n','\n'),8.4,False,navy,'center')
t(3,184,'Five folds × three repetitions × three training seeds. Each fit is scored separately.',8.4,limit=365)
head(204,'b','What each encoder sees during pretraining')
obs='#A8C4DD';target='#936B27';blank='#A2A7A9'
for r,(title,subtitle,fields) in enumerate([('A   With history','All earlier visits','oooho'),('A   Single visit','Target visit only','...h.'),('B   P1 · Reconstruction','History to the cut-off','oo.h.'),('B   P2 · Forecasting','Same history as P1','oo.t.')]):
    y=227+r*29;t(4,y,title,8.6,True);t(4,y+10.5,subtitle,8)
    for j,ch in enumerate(fields):
        x=135+j*19
        if j==4:ch='.'
        if ch=='.':box(x,y-5,13,20,blank,'white',.65,'--')
        else:
            for p in range(6):box(x,y-5+p*3.4,13,2.95,'none',target if ch=='t' or (ch=='h' and p in (1,4)) else obs)
for j,st in [(1,'Cut-off'),(3,'Target')]:t(141.5+j*19,336,st,7.7,True,mid,'center')
for i,(c,s) in enumerate([(obs,'Observed input'),(target,'Prediction target'),('white','Unused visit')]):
    y=228+i*15;box(243,y-3,11,6,blank if i==2 else 'none',c,.65,'--' if i==2 else '-');t(260,y,s,8.25)
t(243,282,'A and P1 hide 15% of\\nthe target features. P2\\nhides the entire visit.'.replace('\\n','\n'),8.2,limit=124)
t(243,321,'Each column represents\\none visit, in time order.'.replace('\\n','\n'),8.2,False,mid)
head(356,'c','Forecast windows and observed visits')
for y,label,left,right,cut,base,end,med in [(387,'HMP2',0,420,56,'Study week 0','420','4 history  /  9 target'),(431,'MSK',-30,84,28,'First transplant','84','7 history  /  2 target'),(475,'HallAB',0,420,56,'First sampling day','420','2 history  /  6 target')]:
    t(3,y,label,9.2,True);x=66;u=364;xc=x+(u-x)*(cut-left)/(right-left)
    box(x,y-6,xc-x,12,'none',obs);box(xc,y-6,u-xc,12,'none',target)
    t((x+xc)/2,y,'History',7.6,True,navy,'center');t((xc+u)/2,y,'Targets',7.8,True,'white','center')
    for a,z in [(x,str(left).replace('-','−')),(xc,str(cut)),(u,end)]+([(x+30*298/114,'0')] if left<0 else []):
        t(a,y+12,z,7.6,False,mid,'center')
    t(x,y-13,'Day 0: '+base,8);t(u,y-13,'Median visits: '+med,8,False,mid,'right')
t(3,502,'Axes show model time in days. The last observed HallAB target was on day 330.',8,False,mid)
f.canvas.draw()
from itertools import combinations
bb=[]
for obj,lim in txt:
    v=obj.get_window_extent().transformed(ax.transData.inverted());bb.append((v,obj.get_text()))
    assert v.x0>=0 and v.y0>=0 and v.x1<=W and v.y1<=H and (not lim or v.width<lim),(obj.get_text(),v)
for (a,st),(b,s2) in combinations(bb,2):assert not a.overlaps(b),(st,s2)
save(f,'fig1_design')
# External estimates, preserving the manuscript markers.
sz=[8,16,32,48,64];ix=np.arange(5)
style={'Scratch':('#151515','D','-','Scratch'),'P2p':('#FFCC00','s','-','P2 forecast'),'P1h15':('#A70070','v','-.','P1 masked'),'LME':('#684000','x','--','LME'),'pooled ridge':('#684000','+','dotted','Pooled ridge'),'Ah15':('#00B140','o','-','A with history'),'As15':('#0A72FF','^','--','A single visit')}
def sty(key):
    c,m,l,lab=style[key];return dict(color=c,marker=m,markeredgecolor='#876700' if key=='P2p' else c,markerfacecolor='white' if key in ('P1h15','As15') else c,ms=4.1,mew=.85,label=lab,lw=1.15,ls=l)
f,axes=plt.subplots(2,2,figsize=(6.9,6.65));f.subplots_adjust(left=.112,right=.983,top=.86,bottom=.102,hspace=.62,wspace=.16)
for row,names in enumerate([['Scratch','P1h15','P2p','LME','pooled ridge'],['Ah15','As15','P1h15','P2p']]):
    y=[.993,.508][row]
    f.text(.021,y,['Mean forecast error','Difference from Scratch'][row],weight='bold',va='top',color=navy,size=10.5)
    handles=[Line2D([],[],**sty(k)) for k in names]
    if row:
        for h in handles:h.set_linestyle('none')
    f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.505,y-.025),frameon=False,ncol=len(names),fontsize=8.5,columnspacing=1.25,handletextpad=.45)
    for col,(mod,lab) in enumerate([('M2','HyperIMTS'),('TPG','t-PatchGNN')]):
        a=axes[row,col]
        a.set_title('abcd'[row*2+col]+'   '+lab,loc='left',fontsize=9.7,weight='bold',color=navy,pad=6)
        a.set_xticks(ix,sz);a.set_xlim(-.46,4.46);a.grid(axis='y',color='#D6DFE5',lw=.55);a.set_axisbelow(True)
        a.tick_params(length=2.4,labelsize=8.6,labelleft=col==0)
        if not row:
            a.set_ylim(7.17,8.04);a.set_yticks([7.2,7.4,7.6,7.8,8])
            for key in names:
                series={r['level']:r['mean'] for r in D['references'] if r['reference']==key} if key in ['LME','pooled ridge'] else {r['level']:r['mean'] for r in D['arm_errors'] if r['model']==mod and r['arm']==key}
                a.plot(ix,[series[k] for k in sz],**sty(key))
        else:
            a.set_ylim(-10.2,10.2);a.set_yticks(range(-10,11,5));a.axhline(0,color=mid,lw=.92)
            for di,key in enumerate(names):
                rr={r['level']:r for r in D['primary'] if r['model']==mod and r['first']==key and r['second']=='Scratch'}
                yy=np.array([rr[k]['relative_pct'] for k in sz]);lo,hi=np.array([rr[k]['relative_ci95'] for k in sz]).T
                assert min(lo)>-10.2 and max(hi)<10.2
                kw=sty(key);kw.update(ls='none',ms=3.9,lw=.9)
                a.errorbar(ix+(di-1.5)*.172,yy,yerr=[yy-lo,hi-yy],capsize=1.65,ecolor=kw['markeredgecolor'],**kw)
        if col==0:a.set_ylabel(['Patient-level CLR MSE','Change in CLR MSE (%)'][row],fontsize=9)
f.text(.54,.023,'HMP2 training patients per fold',ha='center',weight='bold',fontsize=9)
save(f,'fig8_hallab')

