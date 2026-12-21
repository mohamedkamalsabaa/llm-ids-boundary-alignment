"""Run python paper/render_figures.py from the repository root.
Needs NumPy, pandas, matplotlib. Writes three PDFs to reproduced/figures.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
if not __debug__:
    raise SystemExit("Enable assertions to validate the figure data.")
R = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]) / "results"
O=R.parent/"reproduced"/"figures"
O.mkdir(parents=True,exist_ok=True)
navy='#173449'
blue='#185a8b'
teal='#00766b'
orange='#b44b20'
pale='#eaf1f5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(f,n):
    f.savefig(O / f'figure_{n}.pdf', metadata={'Creator': 'Matplotlib', 'CreationDate': None},
              bbox_inches='tight', pad_inches=.045)
    if n == 1:
        f.savefig(O / 'workflow.png', dpi=210, bbox_inches='tight', pad_inches=.045)
    plt.close(f)
f,ax=plt.subplots(figsize=(7.4,2.08))
f.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for i,(title,t1,l1,t2,l2) in enumerate([
('Data and inputs','Feature counts','N-BaIoT  115\nCICIoT2023  46\nRT-IoT2022  81','Reference pipeline','6k / 2k / 2k rows\nFirst 40 fields as text\n128-token limit'),
('Models','Random forests','Baseline and surrogate\nFull or restricted\nfeature sets','QLoRA classifiers','Llama 3.2  1B\nQwen2.5  0.5B / 1.5B\nNF4 base'),
('Input checks','S1   Budget scaling','Absolute and scaled\nbudgets with a median\nfloor for scaling','S2   Visibility','64 rows per model\nCount intact fields\nVIS / AMBIG / HID'),
('Transfer checks','S3   Surrogates','Compare full and\nvisible-feature fits\nFGSM and PGD','S4   Negative control','Perturb HID only\nCheck for unchanged\npredictions'),
('Interpretation','Run outcomes','Three 10-seed sweeps\n32 controlled runs\nRecall and evasion','Input provenance','Trace input groups\nacross splits and\ntraining conditions')]):
    x=i*.201
    ax.add_patch(Rectangle((x,.853),.195,.147,color=navy if i not in [2,3] else teal))
    ax.text(x+.009,.926,title,va='center',color='white',weight='bold',fontsize=8.35)
    for y,t,l in [(.428,t1,l1),(.001,t2,l2)]:
        ax.add_patch(Rectangle((x,y),.195,.409,color=pale if i not in [2,3] else '#e6f3ee'))
        ax.text(x+.009,y+.35,t,weight='bold',fontsize=7.75,va='top')
        ax.text(x+.009,y+.255,l,fontsize=7.4,va='top',linespacing=1.32)
save(f,1)
m=pd.read_csv(R/'followup/analysis/per_run_attack_metrics.csv')
m=m[m['mode']=='training']
org=m[m.arm=='original']
h=pd.read_csv(R/'paper_tables/two_sweeps_from_recorded_summary.csv')
r=org[org.attack=='historical_full_0.01'].sort_values('seed')
s=[int((h[c]==0).sum()) for c in h.columns[1:3]]+[int((r.evaded==0).sum())]
assert s==[4,6,7]
f,(a,b)=plt.subplots(1,2,figsize=(7.35,1.92),gridspec_kw={'width_ratios':[1,1.18]})
f.subplots_adjust(wspace=.66,top=.78,bottom=.21,left=.112,right=.99)
for i,n in enumerate(s):
    for left,v,color in [(0,n,blue),(n,10-n,orange)]:
        a.barh(i,v,height=.67,left=left,color=color)
        a.text(left+v/2,i,str(v),ha='center',va='center',color='white',weight='bold')
a.set(xlim=(0,10),ylim=(2.55,-.55),xticks=range(0,11,2),yticks=range(3),yticklabels=['Sweep 1','Sweep 2','Sweep 3'],xlabel='Training runs')
a.text(0,1.09,'Zero',transform=a.transAxes,color=blue,weight='bold')
a.text(.29,1.09,'Nonzero',transform=a.transAxes,color=orange,weight='bold')
a.text(0,1.34,'(a)  Reference test at ε = 0.01',transform=a.transAxes,weight='bold',fontsize=9)
b.text(-.47,1.34,'(b)  Runs with evasion by budget',transform=b.transAxes,weight='bold',fontsize=9)
for i,(arm,rf,label,n) in enumerate([('original','full','128 · Full',10),('original','window','128 · Window',10),('context512','full','512 · Full',10),('fp16','full','FP16 · Full',6)]):
    for j,e in enumerate(['0.01','0.02','0.05','0.10']):
        q=m[(m.arm==arm)&(m.attack=='historical_'+rf+'_'+e)]
        assert len(q)==n
        k=int((q.evaded>0).sum())
        b.add_patch(Rectangle((j,i),1,1,facecolor=plt.cm.Blues(.06+.8*k/n),ec='white',lw=1.8))
        b.text(j+.5,i+.5,f'{k}/{n}',ha='center',va='center',weight='bold',color='white' if k/n>=.65 else navy,fontsize=8.7)
    b.text(-.08,i+.5,label,ha='right',va='center',fontsize=8.1)
b.set(xlim=(0,4),ylim=(4,0),yticks=[],xticks=np.arange(4)+.5,xticklabels=['0.01','0.02','0.05','0.10'],xlabel='Proportional budget ε')
b.spines[['bottom','left']].set_visible(False)
b.tick_params(length=0)
b.text(-.47,1.09,'Full RF with a paired window RF comparison',transform=b.transAxes,fontsize=7.8,color=blue)
save(f,2)
# Each evasion set is an array of test-row indices. Order the shared group first.
z=np.load(R/'session2_defence/a26_flip_sets.npz')
idx=z['rf_seed11__vulnerable']
assert idx.shape==(300,)
order=np.r_[np.sort(idx),np.setdiff1d(np.arange(2000),idx)]
keys=['rf_seed'+str(k) for k in [11,22,33,44,55]]+['ExtraTrees','HistGB','MLP']+['random_'+v+'_'+str(i) for v in ('support','dense') for i in range(3)]
M=np.stack([np.isin(order,z[k+'__vulnerable'])*(1 if j<8 else 2) for j,k in enumerate(keys)])
assert M[:8,:300].all() and not M[:,300:].any() and (M[8:]>0).any(axis=0).sum()==295
f,(a,b)=plt.subplots(1,2,figsize=(7.3,2.92),gridspec_kw={'width_ratios':[1.06,1]})
f.subplots_adjust(wspace=.39,top=.84,bottom=.16,left=.123,right=.985)
a.imshow(M[:,:300],cmap=ListedColormap([pale,blue,orange]),origin='upper',aspect='auto',interpolation='none',extent=(.5,300.5,13.5,-.5))
a.set(yticks=range(14),yticklabels=['RF '+str(k) for k in [11,22,33,44,55]]+['Extra Trees','HistGB','MLP']+['Support '+str(i) for i in range(1,4)]+['Dense '+str(i) for i in range(1,4)],xticks=[1,100,200,300],xlabel='Record within the shared group')
a.tick_params(axis='y',labelsize=7.1,length=0)
for y in [7.5,10.5]:a.axhline(y,color='white',lw=1.5)
a.text(-.32,1.18,'(a)  Evasion sets on the 300 records',transform=a.transAxes,weight='bold',fontsize=9)
a.text(0,1.05,'Guided',color=blue,transform=a.transAxes,weight='bold')
a.text(.27,1.05,'Random',color=orange,transform=a.transAxes,weight='bold')
a.text(.58,1.05,'No evasion',color='#546978',transform=a.transAxes)
b.text(-.14,1.18,'(b)  Third-sweep cluster margins',transform=b.transAxes,weight='bold',fontsize=9)
b.text(.02,1.05,'Clean',color=blue,transform=b.transAxes,weight='bold')
b.text(.27,1.05,'Perturbed',color=orange,transform=b.transAxes,weight='bold')
for j,(_,row) in enumerate(r.iterrows()):
    p,c=row.cluster_attacked_margin,row.cluster_clean_margin
    b.plot([p,c],[j,j],color='#afc0c9',lw=1,zorder=0)
    b.scatter(c,j,color=blue,s=24)
    b.scatter(p,j,color=orange,s=27,marker='D',edgecolor='white',linewidth=.4)
b.axvline(0,color=navy,ls='--',lw=.75,zorder=0)
b.set(xlim=(-7,14),ylim=(9.6,-.6),xticks=[-5,0,5,10],yticks=range(10),yticklabels=r.seed.astype(str).tolist(),xlabel='Malicious logit − benign logit')
b.tick_params(axis='y',labelsize=7.7,length=0)
# Identify seed labels on the left of the second panel.
b.text(-.05,1.05,'Seed',ha='right',transform=b.transAxes,weight='bold',fontsize=7.7)
save(f,3)
