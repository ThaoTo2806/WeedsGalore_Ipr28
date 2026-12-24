
import sys,hashlib,json,csv,gc,time,math,platform,random,zipfile,tempfile
from pathlib import Path
start=time.monotonic()
D=Path(sys.argv[1]);O=Path(__file__).parent;W=D.parents[1]
account=D.name;seed='ABCDE'.index(account)
def need(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(p,items):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
files={};chain=[];prev=None
for i,label in enumerate(['inventory','protocol','selection','smoke'],1):
    p=D/f'E14_{i:02}_{label}'/f'E14_{i:02}_PASS.json'
    r=read(p)
    need((r['account'],r['seed'],r['status'])==(account,seed,'INVENTORY_PASS' if i==1 else 'PASS'),p)
    if prev:need(r['previous_report_sha256']==prev,'Broken chain '+str(p))
    for n,h in r['outputs'].items():
        q=p.parent/n
        need(sha(q)==h,q)
        files['evidence/'+q.relative_to(D).as_posix()]=q
    files['evidence/'+p.relative_to(D).as_posix()]=p
    prev=sha(p);chain.append(r)
a,b,c,d=chain
proto='b54e47a54ef77b529ddb45af888f13958aeb905bfda6d811bf348f4bb81dc04f'
lock=D/'E14_02_protocol/E14_02_protocol.json'
need(sha(lock)==b['protocol']==c['protocol']==d['protocol']==proto,'Protocol changed')
cfg=read(lock);repo=Path(a['repo']);root=Path(c['rededge_root'])
need(sha(repo/'configs/lodo_q2.json')==cfg['lodo_config_sha256'],'Model config changed')
scripts=repo/'src/scripts'
need(sha(scripts/'e13_report.py')=='9f2f37ae6d4e19707dc4de3fb9107f4571bd9dc3b575f7e110543d416fcd21bb','Metric verifier changed')
sys.path.insert(0,str(scripts))
import e13_common as lib
import e13_fewshot as few
from e13_report import verify_eval
import numpy as np
import torch,transformers
need(lib.VERSION==cfg['dependency_sha256'],'Changed dependencies')
for key in ('steps','lr','weight_decay','checkpoint_rule','sampling_seed'):
    need(cfg[key]==lib.C[key],key)
need(torch.cuda.is_available(),'Enable GPU')
device='cuda:0'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
env=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),device=device,precision='FP32',tf32=False)
need(all(d['environment'][k]==v for k,v in env.items()),'Runtime changed since E14.04. Check GPU and software versions.')
print('E14.05 |',account,seed,env,flush=True)
groups,hashes=lib.inventory(root,sorted(lib.SCENES))
need(hashes==cfg['scene_hashes'],'Changed WeedMap content')
splits={x['test']:x for x in cfg['splits']}
counts={(x['scene'],x['frame']):[int(x[k]) for k in ('background','crop','weed')] for x in rows(D/'E14_03_selection/E14_03_frames.csv')}
for t,split in splits.items():
    pool=sorted(p for p in counts if p[0] in split['adapt'] and sum(counts[p])>0)
    selected=lib.pick(pool,seed,5) if t=='003' else random.Random(cfg['sampling_seed']+100*int(t)+seed).sample(pool,5)
    need([list(p) for p in selected]==c['selection'][t],f'Changed selection {t}')
refs={(int(x['part']),x['arm']):x for x in rows(D/'E14_01_inventory/E14_01_verified_checkpoints.csv')}
sources={}
for j in lib.jobs('zero'):
    if j['seed']!=seed:continue
    key=(j['part'],j['arm'])
    path,h,f=lib.checkpoint(Path(a['e1_root']),Path(a['checkpoint_root']),j)
    need(h==refs[key]['sha256'] and lib.digest(f)==refs[key]['flags_sha256'],key)
    sources[key]=(path,h,f)
need(len(sources)==16,'Checkpoint coverage')
schedule=rows(D/'E14_02_protocol/E14_02_jobs.csv')
jobs=[]
for row in schedule:
    j=dict(row)
    for k in ('part','seed','budget'):j[k]=int(j[k])
    jobs.append(j)
jobs.sort(key=lambda j:(j['budget'],j['part'],j['arm'],j['test']))
def name(j):return lib.key(j)+'_t'+j['test']+'.json'
need(len(jobs)==len({name(j) for j in jobs})==100 and sum(j['budget']==5 for j in jobs)==20,'Schedule')
print('PASS evidence, 16 checkpoints and 5 scene selections')
runs=O/'runs';runs.mkdir(exist_ok=True)
def info(j):
    t=j['test'];sp=splits[t];k=j['budget']
    need(j['seed']==seed and j['account']==account and k in (0,5),j)
    if k:need(j['part']==a['fewshot_part'] and j['validation']==sp['validation'] and j['adapt'].split(',')==sp['adapt'],j)
    _,h,f=sources[j['part'],j['arm']]
    return dict(job=j,protocol=proto,checkpoint=h,flags=lib.digest(f),tiles=c['selection'][t] if k else [],data=hashes,runtime=env)
def validate(obj,j):
    body=dict(obj);h=body.pop('sha256')
    need(lib.digest(body)==h and body['info']==info(j),'Changed/corrupt job '+name(j))
    t=j['test'];trace=body['adaptation']
    def check_eval(ev,s):
        gt=verify_eval(ev,s)
        need(gt=={'/'.join(p):counts[p] for p in groups[s]},'Frame GT mismatch '+s)
    check_eval(body['test'],t)
    if j['budget']:
        need(trace['steps']==100 and trace['checkpoint_rule']==cfg['checkpoint_rule'],'Step rule')
        need(len(trace['loss'])==100 and all(map(math.isfinite,trace['loss'])),'Invalid losses')
        need(len(trace['visits'])==100 and all(trace['visits'].count(i)==20 for i in range(5)),'Invalid visits')
        need(trace['label_counts']==[counts[tuple(x)] for x in c['selection'][t]],'Adaptation support')
        check_eval(trace['validation'],j['validation'])
    else:need(trace=={},'Zero-shot adaptation')
def execute(j):
    t=j['test'];sp=splits[t]
    torch.manual_seed(cfg['sampling_seed']+seed)
    np.random.seed(cfg['sampling_seed']+seed)
    path,h,flags=sources[j['part'],j['arm']]
    model=lib.build(path,flags,device,h)
    trace={}
    if j['budget']:
        # Local module binding only. Reload E1 for each split. Do not mutate lib.C.
        few.C=dict(lib.C,adapt=sp['adapt'],validation=sp['validation'],test=t)
        trace=few.adapt(model,root,[tuple(p) for p in c['selection'][t]],groups[sp['validation']],device,j)
    obj=dict(info=info(j),adaptation=trace,test=lib.evaluate(model,root,groups[t],device))
    obj['sha256']=lib.digest(obj)
    return obj
finished=0
for j in jobs:
    p=runs/name(j)
    if p.exists():validate(read(p),j);finished+=1
print('Verified resume:',finished,'/ 100')
for i,j in enumerate(jobs,1):
    p=runs/name(j)
    if p.exists():continue
    print(f'[{i}/100] START {p.name}',flush=True)
    gc.collect();torch.cuda.empty_cache()
    obj=execute(j);validate(obj,j);lib.write(p,obj)
    print('PASS',p.name,'Weed IoU',obj['test']['metrics']['IoU_weed'],'elapsed min',round((time.monotonic()-start)/60,2),flush=True)
print('E14.06 | Independent file re-read')
summary=[];nt=nv=steps=0
for j in jobs:
    p=runs/name(j);obj=read(p);validate(obj,j)
    files['runs/'+p.name]=p
    nt+=len(obj['test']['frames'])
    if j['budget']:
        nv+=len(obj['adaptation']['validation']['frames']);steps+=obj['adaptation']['steps']
    summary.append(dict(**j,**obj['test']['metrics'],sha256=sha(p)))
need((nt,nv,steps)==(19400,3880,2000),(nt,nv,steps))
table(O/'per_run.csv',summary)
files['per_run.csv']=O/'per_run.csv';files['e14_runner.py']=Path(__file__)
base=dict(account=account,seed=seed,protocol=proto,environment=env,zero_runs=80,fewshot_runs=20,total_runs=100)
for i,details in [(5,dict(run_hashes={name(j):sha(runs/name(j)) for j in jobs})),(6,dict(test_image_evaluations=nt,validation_image_evaluations=nv,optimizer_steps=steps,summary_sha256=sha(O/'per_run.csv')))]:
    p=O/f'E14_{i:02}_PASS.json'
    lib.write(p,dict(base,status='PASS',previous_report_sha256=prev,**details))
    prev=sha(p);files[p.name]=p
print('E14.07 | Verified archive')
manifest=dict(base,status='PASS',previous_report_sha256=prev,test_image_evaluations=nt,validation_image_evaluations=nv,optimizer_steps=steps,scope=cfg['scope'],files={n:sha(p) for n,p in files.items()})
target=W/f'E14_WeedMap_Account_{account}_Seed{seed}.zip'
tmp=O/'archive.partial'
if target.exists():
    with zipfile.ZipFile(target) as z:need(json.loads(z.read('E14_07_PASS.json'))==manifest,'Existing ZIP differs. Preserve it before making another export.')
else:
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n,p in files.items():z.write(p,n)
        z.writestr('E14_07_PASS.json',json.dumps(manifest,indent=2,sort_keys=True))
with zipfile.ZipFile(target if target.exists() else tmp) as z:
    need(z.testzip() is None and len(z.namelist())==len(files)+1,'Bad ZIP')
    need(json.loads(z.read('E14_07_PASS.json'))==manifest,'Manifest mismatch')
    for n,h in manifest['files'].items():need(hashlib.sha256(z.read(n)).hexdigest()==h,n)
if not target.exists():tmp.rename(target)
side=Path(str(target)+'.sha256')
side.write_text(sha(target)+'  '+target.name+'\n',encoding='utf-8')
lib.write(O/'E14_07_PASS.json',manifest)
print('ZIP:',target,'\nSHA file:',side,'\nSHA-256:',sha(target))
print('E14.07 EXPORT PASS |',account,'| 80 zero + 20 few | 19,400 test | 3,880 validation | 2,000 updates')
