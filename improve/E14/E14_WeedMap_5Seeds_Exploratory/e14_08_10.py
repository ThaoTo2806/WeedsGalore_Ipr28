from pathlib import Path,PurePosixPath
import sys,hashlib,json,csv,zipfile,re,math,itertools,random,time
from collections import Counter,defaultdict
import numpy as np
I,W,O=map(Path,sys.argv[1:4])
P='b54e47a54ef77b529ddb45af888f13958aeb905bfda6d811bf348f4bb81dc04f'
support={'000':[221,13339985,884498,822543],'001':[176,11005440,554380,820688],'002':[252,21319437,740322,316637],'003':[204,12000413,668227,343799],'004':[117,10300373,424640,232110]}
sc=list(support); seeds=list(range(5))
arms=['no_llr','raw_msi','f1','raw_rgb_nir']
names=['No refinement','Direct five-band','Stage-1','RGB + NIR']
metrics=['IoU_weed','mIoU','WeedF1','WeedRecall','WeedPrecision','IoU_crop','IoU_bg']
def ck(x,msg):
    if not x:raise RuntimeError(str(msg))
def dig(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,obj):p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
def verify(e,t):
    frames=e['frames']
    ck(set(frames)==set(gt[t]),'Frame IDs '+t)
    mat=np.asarray(list(frames.values()))
    ck(mat.shape==(support[t][0],3,3) and mat.dtype.kind in 'iu' and (mat>=0).all(),'CM '+t)
    ck(mat.sum(2).tolist()==[gt[t][k] for k in frames],'GT '+t)
    cm=mat.sum(0); a=cm.sum(1);b=cm.sum(0);d=cm.diagonal()
    ck(cm.tolist()==e['cm'] and a.tolist()==support[t][1:],'Support '+t)
    iou=100.*d/(a+b-d)
    m=dict(IoU_bg=iou[0],IoU_crop=iou[1],IoU_weed=iou[2],mIoU=iou.mean(),WeedRecall=100.*d[2]/a[2],WeedPrecision=100.*d[2]/b[2] if b[2] else None,WeedF1=200.*d[2]/(a[2]+b[2]),n_valid_pixels=a.sum(),n_crop_gt_pixels=a[1],three_class_metrics_available=True)
    for k,v in m.items():
        x=e['metrics'][k]
        ck(x is None if v is None else x is not None and math.isclose(x,v,abs_tol=1e-9,rel_tol=0),f'Metric mismatch {t} {k}')
    return e['metrics']
print('E14.08 | Checking 5 exports')
idx=defaultdict(list)
for p in I.rglob('*'):
    if p.name=='E14_07_PASS.json' or p.name.lower().endswith(('.zip','.zip.sha256')):
        if p.is_file():idx[p.name].append(p)
records={};runtime=[];labels=[];inputs={};common=None
for s,acc in enumerate('ABCDE'):
    stem=f'E14_WeedMap_Account_{acc}_Seed{s}.zip'
    archives=idx[stem]+([W/stem] if (W/stem).is_file() else [])
    z=None
    if not archives:
        candidates=[p for p in idx['E14_07_PASS.json'] if read(p).get('account')==acc and (p.parent/'runs').is_dir()]
        if not candidates:
            for key,paths in list(idx.items()):
                if not key.lower().endswith('.zip'):continue
                for p in paths:
                    if 'e14' not in str(p).lower() or not zipfile.is_zipfile(p):continue
                    with zipfile.ZipFile(p) as tmp:
                        if 'E14_07_PASS.json' in tmp.namelist() and json.loads(tmp.read('E14_07_PASS.json')).get('account')==acc:archives.append(p)
    if archives:
        ck(len({sha(p) for p in archives})==1,'Different ZIPs '+acc)
        path=archives[0];z=zipfile.ZipFile(path)
        ck(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),path)
        key,=[k for k in z.namelist() if k.split('/')[-1]=='E14_07_PASS.json']
        prefix=key[:-len('E14_07_PASS.json')]
        def get(n):return z.read(prefix+n)
        sides=set(idx[stem+'.sha256']+[p for p in [Path(str(path)+'.sha256')] if p.is_file()])
        for f in sides:ck(sha(path) in f.read_text().lower(),'Wrong ZIP checksum '+acc)
        mode='ZIP_SHA256_AND_MEMBERS' if sides else 'ZIP_CRC_AND_MEMBERS'
    else:
        ck(len(candidates)==1,f'{acc}: expected {stem} or extracted E14_07_PASS.json + runs/. Found {candidates}. Check Add Input.')
        path=candidates[0].parent
        def get(n):return (path/n).read_bytes()
        mode='EXTRACTED_MEMBERS_ONLY'
    folder=O/'accounts'/acc;folder.mkdir(parents=True)
    raw=get('E14_07_PASS.json');m=json.loads(raw)
    ck((m['account'],m['seed'],m['protocol'],m['status'],m['total_runs'])==(acc,s,P,'PASS',100),acc)
    (folder/'E14_07_PASS.json').write_bytes(raw)
    for n,h in m['files'].items():
        pp=PurePosixPath(n)
        ck(not pp.is_absolute() and '..' not in pp.parts and str(pp)==n and n!='E14_07_PASS.json',n)
        buf=get(n);ck(dig(buf)==h,f'{acc} SHA {n}')
        dest=folder/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(buf)
    if z:z.close()
    inputs[acc]=dict(path=str(path),mode=mode,manifest_sha256=dig(raw),zip_sha256=sha(path) if z else None)
    E=folder/'evidence';prev=None
    for i,suffix in enumerate(['inventory','protocol','selection','smoke','',''],1):
        f=(E/f'E14_{i:02}_{suffix}' if suffix else folder)/f'E14_{i:02}_PASS.json'
        q=read(f)
        ck(q['account']==acc and q['seed']==s and q['status']==('INVENTORY_PASS' if i==1 else 'PASS'),f)
        if prev:ck(q['previous_report_sha256']==prev and q['protocol']==P,f)
        for n,h in q.get('outputs',{}).items():ck(m['files'].get((f.parent/n).relative_to(folder).as_posix())==h,n)
        if i==4:ck(q['environment']=={**m['environment'],'device_count':q['environment']['device_count']},'Smoke environment '+acc)
        if i==5:rh=q['run_hashes']
        if i==6:ck(sha(folder/'per_run.csv')==q['summary_sha256'],'Summary hash')
        prev=sha(f)
    ck(m['previous_report_sha256']==prev,'Chain '+acc)
    lock=E/'E14_02_protocol/E14_02_protocol.json'
    ck(sha(lock)==P,'Protocol file '+acc)
    cfg=read(lock);S=E/'E14_03_selection'
    sel=read(S/'E14_03_selection.json')
    gt={t:{} for t in sc}
    for row in rows(S/'E14_03_frames.csv'):
        t=row['scene'];gt[t][t+'/'+row['frame']]=[int(row[x]) for x in ('background','crop','weed')]
    if common is None:common=gt
    ck(common==gt,'GT differs '+acc)
    refs={(int(x['part']),x['arm']):x for x in rows(E/'E14_01_inventory/E14_01_verified_checkpoints.csv')}
    env=m['environment']; runtime.append(dict(account=acc,seed=s,**env))
    expected=set()
    for split in cfg['splits']:
        t,v,ad=split['test'],split['validation'],split['adapt']
        picks=sel[t]
        ck(sorted([t,v,*ad])==sc and len(picks)==len(set(map(tuple,picks)))==5 and all(p[0] in ad for p in picks),t)
        cnt=[gt[p[0]]['/'.join(p)] for p in picks]
        ck(all(sum(x)>0 for x in cnt),'Empty adaptation tile')
        labels.append(dict(seed=s,test=t,validation=v,valid=sum(map(sum,cnt)),crop=sum(x[1] for x in cnt),weed=sum(x[2] for x in cnt),weed_positive_tiles=sum(x[2]>0 for x in cnt)))
        for i,fold in enumerate(cfg['source_folds']):
            part=4*s+i+1
            for k in ([0,5] if i==0 else [0]):
                for arm in arms:
                    n=f'{arm}_p{part:02}_k{k:02}_t{t}.json';expected.add(n)
                    pathrun=folder/'runs'/n
                    ck(sha(pathrun)==rh[n]==m['files']['runs/'+n],n)
                    obj=read(pathrun); h=obj.pop('sha256')
                    ck(h==dig(json.dumps(obj,sort_keys=True,allow_nan=False).encode()),n)
                    info=obj['info'];ref=refs[part,arm]
                    j=dict(account=acc,seed=s,part=part,fold=fold,arm=arm,budget=k,test=t,validation=v if k else '',adapt=','.join(ad) if k else '')
                    ck(info['job']==j and info['protocol']==P and info['runtime']==env and info['data']==cfg['scene_hashes'],n)
                    ck(info['checkpoint']==ref['sha256'] and info['flags']==ref['flags_sha256'] and info['tiles']==(picks if k else []),n)
                    trace=obj['adaptation']
                    if k:
                        ck(trace['steps']==100 and trace['checkpoint_rule']==cfg['checkpoint_rule'] and trace['label_counts']==cnt and len(trace['loss'])==100 and all(map(math.isfinite,trace['loss'])) and Counter(trace['visits'])==Counter({u:20 for u in range(5)}),n)
                        verify(trace['validation'],v)
                    else:ck(trace=={},n)
                    records[s,t,arm,i,k]=dict(**j,**verify(obj['test'],t))
    ck(len(expected)==100 and expected==set(rh)=={n[5:] for n in m['files'] if n.startswith('runs/')},acc)
    print('PASS',acc,mode,env['torch'],env['cuda'],env['cudnn'],'| 100 runs')
ck(len(records)==500,'Missing runs')
G=defaultdict(list)
for row in runtime:G[tuple(row[k] for k in ['python','torch','cuda','cudnn','transformers','gpu'])].append(row['seed'])
print('Runtime strata (descriptive only)',dict(G))
save(O/'E14_08_PASS.json',dict(protocol=P,status='PASS',inputs=inputs,groups=list(G.values()),runs=500))
print('E14.09 | paired seed bootstrap and publication')
pub=O/'publication';pub.mkdir()
def table(n,L):
    with (pub/(n+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(L[0]));w.writeheader();w.writerows(L)
    print(n,len(L))
table('A_runs',list(records.values()));table('B_labels',labels);table('C_environments',runtime)
draw=np.array(list(itertools.product(seeds,repeat=5)))
def stats(y):
    y=np.array(y,float)
    if not np.isfinite(y).all():return dict(mean=None,sd=None,ci_low=None,ci_high=None)
    l,h=np.percentile(y[draw].mean(1),[2.5,97.5])
    return dict(mean=y.mean(),sd=y.std(ddof=1),ci_low=l,ci_high=h)
scopes=['zero_four_folds','zero_fixed','five_fixed']
A={};summ=[];paired=[];by=[]
for scope in scopes:
    for arm in arms:
        for met in metrics:
            vals=np.array([[[records[s,t,arm,i,5 if scope=='five_fixed' else 0][met] for i in (range(4) if scope=='zero_four_folds' else [0])] for t in sc] for s in seeds],float).mean(2)
            for t,y in zip(sc+['macro'],[*vals.T,vals.mean(1)]):
                A[scope,arm,met,t]=y
                summ.append(dict(scope=scope,arm=arm,metric=met,scene=t,**stats(y)))
                for s,u in enumerate(y):by.append(dict(scope=scope,arm=arm,metric=met,scene=t,seed=s,value=u if np.isfinite(u) else None))
def contrast(scope,arm,refscope,ref,met,t):
    y=A[scope,arm,met,t]-A[refscope,ref,met,t]
    ok=np.isfinite(y).all()
    paired.append(dict(scope=scope,arm=arm,reference_scope=refscope,reference=ref,metric=met,scene=t,**stats(y),positive_seeds=int((y>0).sum()) if ok else None,**{'seed'+str(i):u if np.isfinite(u) else None for i,u in enumerate(y)},**{'group_'+'_'.join(map(str,g)):y[g].mean() if np.isfinite(y[g]).all() else None for g in G.values()}))
for met,t in itertools.product(metrics,sc+['macro']):
    for scope in scopes:
        for ref,arm in itertools.combinations(arms,2):contrast(scope,arm,scope,ref,met,t)
    for arm in arms:contrast('five_fixed',arm,'zero_fixed',arm,met,t)
table('D_by_seed',by);table('E_summary',summ);table('F_paired',paired)
gain=[x for x in paired if x['metric']=='IoU_weed' and x['scope']!=x['reference_scope']]
table('G_weed_gain',gain)
loo=[]
for arm in arms:
    for t in sc:
        y=np.mean([A['five_fixed',arm,'IoU_weed',u]-A['zero_fixed',arm,'IoU_weed',u] for u in sc if u!=t],0)
        loo.append(dict(arm=arm,omitted=t,**stats(y)))
table('H_leave_one_scene_out',loo)
for x in gain:
    if x['scene']=='macro':print(x['arm'],'5 minus 0 Weed IoU (pp): %.3f [%.3f, %.3f]'%(x['mean'],x['ci_low'],x['ci_high']),x['positive_seeds'],'/5')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
colors=['#546577','#be5408','#006fa8','#008165']
def emit(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(pub/(name+'.'+ext),dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig);print('PASS',name)
for num,met in enumerate(['IoU_weed','mIoU']):
    fig,xx=plt.subplots(1,3,figsize=(10,3.0),layout='constrained')
    mats=[np.array([[A[q,a,met,t].mean() for t in sc] for a in arms]) for q in scopes]
    low,high=np.min(mats),np.max(mats)
    for i,(ax,M,title) in enumerate(zip(xx,mats,['Zero-shot · 4 folds','Zero-shot · fixed fold','5-shot · fixed fold'])):
        im=ax.imshow(M,cmap='Blues',vmin=low,vmax=max(high,low+.001),aspect='auto')
        for (u,v),val in np.ndenumerate(M):ax.text(v,u,f'{val:.1f}',ha='center',va='center',color='white' if val>low+.55*(high-low) else '#192837')
        ax.set_xticks(range(5),sc);ax.set_yticks(range(4),names if not i else ['']*4);ax.set_title(title);ax.set_xlabel('Test scene')
    fig.colorbar(im,ax=xx,label=['Weed IoU (%)','mIoU (%)'][num])
    emit(fig,['Fig_A_weed','Fig_B_miou'][num])
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
for i,arm in enumerate(arms):
    for j,t in enumerate(sc+['macro']):
        x=next(x for x in gain if x['arm']==arm and x['scene']==t)
        y=x['mean']
        ax.plot([x['ci_low'],x['ci_high']],[j+i*.17]*2,color=colors[i])
        ax.scatter(y,j+i*.17,color=colors[i],s=20,label=names[i] if j==0 else None)
ax.axvline(0,ls='--',color='gray');ax.set_yticks(np.arange(6)+.255,sc+['Macro']);ax.invert_yaxis();ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
ax.set_xlabel('Weed IoU difference (pp) · 5-shot minus matched zero-shot')
emit(fig,'Fig_C_gain')
fig,ax=plt.subplots(figsize=(7,3.4),layout='constrained')
for i,arm in enumerate(arms):
    x=[v for v in loo if v['arm']==arm]
    ax.plot(sc,[v['mean'] for v in x],marker='o',color=colors[i],label=names[i])
ax.set_xlabel('Omitted test scene');ax.set_ylabel('Mean 5-shot gain (pp)');ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1))
emit(fig,'Fig_D_omission')
fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
for s in seeds:
    ax.scatter(np.arange(5)+(s-2)*.09,[next(v['weed'] for v in labels if v['seed']==s and v['test']==t) for t in sc],label=f'Seed {s}')
ax.set_xticks(range(5),sc);ax.set_xlabel('Test scene');ax.set_ylabel('Weed pixels in 5 adaptation tiles');ax.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
emit(fig,'Fig_E_support')
(pub/'Notes.txt').write_text("""Exploratory RedEdge transfer. A/B: means over seeds per test scene. Four-fold zero-shot averages source folds within each seed. Fixed fold holds out 25 May in source data. C: paired gains and unadjusted percentile intervals (3,125 resamples over 5 seeds). Macro weights the 5 fixed scenes equally before resampling. D: omission sensitivity without retraining. E: adaptation labels, not test labels. Missing ratios are undefined. Runtime groups are descriptive and confounded with seeds. No population-level scene inference. Scene 003 was previously examined in E13. Extracted members are checked against supplied manifests. ZIP checksums are verified only where both archive and checksum are accessible.""")
save(O/'E14_09_PASS.json',dict(status='PASS',protocol=P,previous=sha(O/'E14_08_PASS.json'),outputs={p.name:sha(p) for p in pub.iterdir()}))
print('E14.10 | Final export')
def pack(folder,name,manifest):
    target=O.parent/(name+'.zip')
    files={p.relative_to(folder).as_posix():p for p in folder.rglob('*') if p.is_file()}
    meta=dict(status='VERIFIED_EXPLORATORY_EXPORT',protocol=P,zero=400,few=100,test_images=97000,validation_images=19400,optimizer_steps=10000,files={k:sha(p) for k,p in files.items()})
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for k,p in files.items():z.write(p,k)
        z.writestr(manifest,json.dumps(meta,sort_keys=True,indent=2))
    with zipfile.ZipFile(target) as z:
        ck(z.testzip() is None and json.loads(z.read(manifest))==meta,target)
        for k,h in meta['files'].items():ck(dig(z.read(k))==h,k)
    h=sha(target);Path(str(target)+'.sha256').write_text(h+'  '+target.name+'\n')
    print(target,h)
pack(pub,'E14_Publication','publication_manifest.json')
pack(O,'E14_WeedMap_5Seeds_Exploratory','E14_10_EXPORT.json')
print('E14.10 EXPORT PASS | 500 runs | 5 figures | 8 tables')
