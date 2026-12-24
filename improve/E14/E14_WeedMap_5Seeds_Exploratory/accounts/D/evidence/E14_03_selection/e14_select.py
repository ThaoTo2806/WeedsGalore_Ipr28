
import sys,json,hashlib,csv,random,time
from pathlib import Path
from collections import Counter
start=time.monotonic()
D=Path(sys.argv[1]); account=D.name; seed='ABCDE'.index(account)
out=D/'E14_03_selection'
def need(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def table(p): 
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,sort_keys=True,indent=2),encoding='utf-8');tmp.replace(p)
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
p1=D/'E14_01_inventory/E14_01_PASS.json'
p2=D/'E14_02_protocol/E14_02_PASS.json'
a,b=read(p1),read(p2)
need(b['previous_report_sha256']==sha(p1),'Inventory changed; rerun E14.02')
for p,r,status in [(p1,a,'INVENTORY_PASS'),(p2,b,'PASS')]:
    need((r['account'],r['seed'],r['status'])==(account,seed,status),p)
    for n,h in r['outputs'].items():need(sha(p.parent/n)==h,n)
lock=p2.parent/'E14_02_protocol.json'
need(sha(lock)==b['protocol']=='b54e47a54ef77b529ddb45af888f13958aeb905bfda6d811bf348f4bb81dc04f','E14 protocol differs from A')
cfg=read(lock); meta=read(p2.parent/'data.json')
root=Path(b['rededge_root']);repo=Path(a['repo'])
sys.path.insert(0,str(repo/'src/scripts'))
import e13_common as c
import numpy as np
need(c.VERSION==cfg['dependency_sha256'] and sha(repo/'configs/lodo_q2.json')==cfg['lodo_config_sha256'],'Changed dependencies')
print('PASS evidence and protocol',account,seed)
scenes=sorted(c.SCENES)
splits=cfg['splits']
need(sorted(x['test'] for x in splits)==sorted(x['validation'] for x in splits)==scenes,'Rotation')
jobs=table(p2.parent/'E14_02_jobs.csv')
expected=set()
for x in splits:
    t,v,ad=x['test'],x['validation'],x['adapt']
    need(len(ad)==3 and sorted(ad+[v,t])==scenes,'Overlap '+t)
    for i,fold in enumerate(cfg['source_folds']):
        for arm in cfg['arms']:
            for k in ([0,5] if i==0 else [0]):
                expected.add((account,str(seed),str(4*seed+i+1),fold,arm,str(k),t,v if k else '',','.join(ad) if k else ''))
cols='account seed part fold arm budget test validation adapt'.split()
need(len(jobs)==len(expected)==100 and {tuple(j[k] for k in cols) for j in jobs}==expected,'Schedule mismatch')
print('PASS schedule | 80 zero + 20 few')
counts={}; images={}; inventory=[]
for s in scenes:
    h=hashlib.sha256()
    pairs=[(s,f) for f in c.wm.discover_frames(c.folder(root,s),s)]
    need([list(p) for p in pairs]==meta['frames'][s],'Frame list '+s)
    for pair in pairs:
        X,Y=c.tile(root,pair)
        raw=X.tobytes()
        h.update(str((pair,X.shape)).encode());h.update(raw);h.update(Y.tobytes())
        n=np.bincount(Y[Y>=0],minlength=3).tolist()
        counts[pair]=[sum(n),*n]
        images[pair]=hashlib.sha256(raw).hexdigest()
        inventory.append(dict(scene=s,frame=pair[1],valid=sum(n),background=n[0],crop=n[1],weed=n[2],image_sha256=images[pair]))
    need(h.hexdigest()==cfg['scene_hashes'][s]==b['scene_hashes'][s],'Data changed '+s)
    print('PASS',s,'frames',len(pairs),'eligible',sum(counts[p][0]>0 for p in pairs))
need(len(counts)==970,'Frame coverage')
selected={};details=[];summary=[]
for x in splits:
    t,v,ad=x['test'],x['validation'],x['adapt']
    pool=sorted(p for p in counts if p[0] in ad and counts[p][0]>0)
    if t=='003':
        need(len(pool)==296 and ad==c.C['adapt'] and v==c.C['validation'],'E13 pool mismatch')
        picks=c.pick(pool,seed,5)
        for pair,row in zip(picks,c.C['historical_tiles'][str(seed)],strict=True):
            need(list(pair)==row[:2] and counts[pair]==row[2:],'Historical tile '+str(pair))
        print('PASS E13 historical selection and pixel counts')
    else:
        picks=random.Random(cfg['sampling_seed']+100*int(t)+seed).sample(pool,5)
    need(len(set(picks))==5 and set(picks)<=set(pool),t)
    hold={images[p] for p in counts if p[0] in (t,v) and counts[p][0]>0}
    need(not any(images[p] in hold for p in picks),'Exact image overlap with test/validation '+t)
    need(len({images[p] for p in picks})==5,'Duplicate selected content '+t)
    selected[t]=[list(p) for p in picks]
    for i,p in enumerate(picks,1):
        n=counts[p]
        details.append(dict(account=account,seed=seed,test=t,validation=v,order=i,scene=p[0],frame=p[1],valid=n[0],background=n[1],crop=n[2],weed=n[3],image_sha256=images[p]))
    valid,bg,crop,weed=map(sum,zip(*(counts[p] for p in picks)))
    pos=sum(counts[p][3]>0 for p in picks)
    summary.append(dict(test=t,validation=v,pool=len(pool),tiles=5,valid=valid,background=bg,crop=crop,weed=weed,weed_positive_tiles=pos))
    print(f'Test {t} | pool {len(pool)} | valid {valid:,} | crop {crop:,} | weed {weed:,} | weed-positive {pos}/5')
need(len(details)==25,'Selection coverage')
sel=out/'E14_03_selection.json'
if sel.exists():need(read(sel)==selected,'Selection differs from earlier lock')
write(sel,selected)
save('E14_03_frames.csv',inventory);save('E14_03_tiles.csv',details);save('E14_03_budgets.csv',summary)
paths=[sel,out/'E14_03_frames.csv',out/'E14_03_tiles.csv',out/'E14_03_budgets.csv',Path(__file__)]
report=out/'E14_03_PASS.json'
write(report,dict(status='PASS',account=account,seed=seed,protocol=b['protocol'],previous_report_sha256=sha(p2),selection=selected,rededge_root=str(root),frames=970,zero_jobs=80,few_jobs=20,training_performed=False,inference_performed=False,overlap_scope='Within each split: scene IDs and exact selected image content versus test/validation. Spatial overlap not assessed.',outputs={p.name:sha(p) for p in paths}))
print('Report:',report,'SHA-256:',sha(report))
print('E14.03 PASS | 5 splits | 25 tile selections | no training |',round(time.monotonic()-start,1),'s')
