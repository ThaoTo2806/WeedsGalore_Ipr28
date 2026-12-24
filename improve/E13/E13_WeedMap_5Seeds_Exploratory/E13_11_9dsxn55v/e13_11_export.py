
import csv,json,hashlib,sys,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
src,out=map(Path,sys.argv[1:3])
base=src.parent
rep=base/'report'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def verify(p,h):
    check(sha(p)==h,p)
    return json.loads(p.read_bytes())
t=verify(src/'E13_10_SENSITIVITY.json',sys.argv[3])
a=verify(base/'E13_09c_RUNTIME_AWARE_PASS.json',t['previous_sha256'])
r=verify(rep/'E13_RUNTIME_AWARE_PASS.json',a['report_sha256'])
for folder,items in [(src,t['outputs']),(rep,r['outputs']),(base/'runs',r['run_hashes']),(base/'runtime_audit',a['outputs'])]:
    for n,h in items.items():check(sha(folder/n)==h,n)
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
S=read(rep/'summary.csv')
D=read(src/'paired_sensitivity.csv')
L=read(src/'label_budget.csv')
B=read(rep/'by_seed.csv')
check([len(x) for x in (S,D,L,B)]==[140,378,15,100],'Coverage mismatch')
print('PASS evidence and coverage')
Z='zero_four_source_folds'; F='fixed_source_fold'
arms=['no_llr','raw_msi','f1','raw_rgb_nir']
names=['No refinement','Direct five-band','Stage-1','RGB + NIR']
colors=['#536578','#bc5406','#0069a8','#008367']
markers=['o','v','s','D']
ks=['0','1','5','10']
W='IoU_weed'
def fixed(x):return x['scope']==F and x['metric']==W
gain=[x for x in D if fixed(x) and x['arm']==x['reference']]
comp=[x for x in D if x['metric']==W and x['arm']!=x['reference']]
check(len(gain)==24 and len(comp)==30,'Contrast coverage')
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(name,len(rows))
table('Table_A_zero_four_folds',[x for x in S if x['scope']==Z])
table('Table_B_fixed_fold',[x for x in S if x['scope']==F])
table('Table_C_weed_budget_contrasts',gain)
table('Table_D_weed_model_contrasts',comp)
table('Table_E_label_budget',L)
table('Table_F_runtime_groups',read(src/'weed_iou_groups.csv'))
table('Table_G_all_paired_sensitivity',D)
table('Table_H_by_seed',B)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold','axes.axisbelow':True})
def panel(n=2,h=3.1):
    fig,ax=plt.subplots(1,n,figsize=(8.6,h),squeeze=False,layout='constrained')
    for p in ax[0]:p.grid(alpha=.2)
    return fig,ax[0]
def export(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(out/(name+'.'+ext),dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig);print('PASS',name)
def point(p,x,i,y=None,c=None,m=None):
    v,l,h=[float(x[k]) for k in ('mean','ci_low','ci_high')]
    p.errorbar(v,i if y is None else y,xerr=[[max(0,v-l)],[max(0,h-v)]],fmt=m or markers[i],color=c or colors[i],capsize=3,lw=1.5)
def labels(p):
    p.set_yticks(range(4),names);p.set_ylim(3.55,-.55)
def zero(p):
    p.axvline(0,ls='--',color='#555',lw=.9)
idx={(x['scope'],x['arm'],x['budget'],x['metric']):x for x in S}
fig,ax=panel()
for p,m,title in zip(ax,[W,'mIoU'],['(a) Weed IoU','(b) Three-class mIoU']):
    for i,arm in enumerate(arms):point(p,idx[Z,arm,'0',m],i)
    labels(p);p.set_title(title);p.set_xlabel('Zero-shot score (%)')
export(fig,'Fig_A_zero_four_folds')
fig,ax=panel(h=3.6)
for p,m,title in zip(ax,[W,'mIoU'],['(a) Weed IoU','(b) Three-class mIoU']):
    for i,arm in enumerate(arms):
        y=[float(idx[F,arm,k,m]['mean']) for k in ks]
        p.plot([0,1,5,10],y,marker=markers[i],color=colors[i],label=names[i],lw=1.6,ms=5)
    p.set_xticks([0,1,5,10]);p.set_title(title);p.set_xlabel('Adaptation tiles');p.set_ylabel('Mean score (%)')
ax[0].legend(fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(1.1,-.19),ncol=4)
export(fig,'Fig_B_fixed_fold_transfer')
fig,ax=panel(3)
for p,(k,ref) in zip(ax,[('1','0'),('5','0'),('10','5')]):
    zero(p)
    for i,arm in enumerate(arms):
        x,=[x for x in gain if (x['arm'],x['budget'],x['reference_budget'])==(arm,k,ref)]
        point(p,x,i)
    labels(p);p.set_title(k+' vs '+ref+' tiles');p.set_xlabel('Δ Weed IoU (pp)')
    if p!=ax[0]:p.tick_params(labelleft=False)
lim=[p.get_xlim() for p in ax]
for p in ax:p.set_xlim(min(x[0] for x in lim),max(x[1] for x in lim))
export(fig,'Fig_C_paired_gains')
fig,ax=panel(h=3.5)
for p,field,title in zip(ax,['valid','weed'],['(a) Valid pixels','(b) Weed pixels']):
    for i,k in enumerate(ks[1:]):
        v=[int(next(x[field] for x in L if x['seed']==str(s) and x['budget']==k)) for s in range(5)]
        bars=p.bar([s+(i-1)*.26 for s in range(5)],v,.25,color=colors[i],label=k+'-shot')
        for b,n in zip(bars,v):
            if n==0:p.text(b.get_x()+.125,0,'0',ha='center',va='bottom',fontsize=8)
    p.set_xticks(range(5));p.set_xlabel('Seed');p.set_title(title);p.ticklabel_format(style='plain',axis='y')
ax[0].legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(1.1,-.18))
export(fig,'Fig_D_label_support')
fig,ax=panel(h=3.6)
for p,(k,ref) in zip(ax,[('5','0'),('10','5')]):
    zero(p)
    for i,arm in enumerate(arms):
        x,=[x for x in gain if (x['arm'],x['budget'],x['reference_budget'])==(arm,k,ref)]
        for s in range(5):
            g=s in (0,2)
            p.scatter(float(x['seed_'+str(s)]),i+(s-2)*.115,c=colors[2 if g else 1],marker='o' if g else 's',s=24)
    labels(p);p.set_title(k+' vs '+ref+' tiles');p.set_xlabel('Paired Δ Weed IoU (pp)')
ax[0].legend(handles=[Line2D([],[],ls='',marker=m,color=c,label=n) for m,c,n in [('o',colors[2],'cu128 · seeds 0, 2'),('s',colors[1],'cu130 · seeds 1, 3, 4')]],frameon=False,loc='upper center',bbox_to_anchor=(1.1,-.19),ncol=2)
export(fig,'Fig_E_seed_deltas')
(out/'Captions.txt').write_text('''Exploratory WeedMap transfer on a single previously examined test scene (003, 204 tiles). Five paired seeds. Intervals are unadjusted 95% percentile intervals over 3,125 ordered paired seed resamples. They do not capture target-scene sampling uncertainty.
A. Zero-shot performance averaged across four source folds within each seed. Points show means and bars show intervals.
B. Mean performance by adaptation budget using the same source fold (held-out 25 May) for every budget, including zero.
C. Paired effects of changing the tile budget on Weed IoU. Positive values indicate improvement. Bars show intervals. pp = percentage points.
D. Label support by seed for nested budgets. Three one-tile selections contain background only.
E. Each point is one seed-specific difference. Python, CUDA and cuDNN versions vary with seed group. The groups cannot identify a causal runtime effect or establish equivalence. The two panels use separate scales.
CSV differences are arm minus reference. In budget comparisons, the reference budget is subtracted. f1 denotes the Stage-1 model. The original strict runtime check failed. Member hashes were verified for extracted inputs, not original ZIP bytes.
''',encoding='utf-8')
outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()}
check(len(outputs)==25,'Expected 15 figures, 8 tables, captions and script')
(out/'E13_11_PASS.json').write_text(json.dumps(dict(status='PUBLICATION_EXPORT_PASS',previous_sha256=sys.argv[3],protocol=r['protocol'],strict_runtime_pass=False,outputs=outputs),indent=2))
