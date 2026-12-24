
import sys,json,hashlib,csv,gc,time,platform,shutil,subprocess
from pathlib import Path
D=Path(sys.argv[1]); account=D.name; seed='ABCDE'.index(account)
out=D/'E14_04_smoke'; start=time.monotonic()
def need(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
prev=None
reports=[]
for i,folder in enumerate(['inventory','protocol','selection'],1):
    p=D/f'E14_{i:02}_{folder}'/f'E14_{i:02}_PASS.json'
    r=read(p)
    need((r['account'],r['seed'],r['status'])==(account,seed,'INVENTORY_PASS' if i==1 else 'PASS'),p)
    if prev:need(r['previous_report_sha256']==prev,'Evidence chain mismatch')
    for n,h in r['outputs'].items():need(sha(p.parent/n)==h,n)
    prev=sha(p);reports.append(r);print('PASS',p.name)
a,b,c=reports
repo=Path(a['repo']); root=Path(c['rededge_root'])
protocol='b54e47a54ef77b529ddb45af888f13958aeb905bfda6d811bf348f4bb81dc04f'
need(b['protocol']==c['protocol']==protocol==sha(D/'E14_02_protocol/E14_02_protocol.json'),'Protocol mismatch')
need(sha(repo/'configs/lodo_q2.json')==a['lodo_config_sha256'],'Changed model config')
sys.path.insert(0,str(repo/'src/scripts'))
import e13_common as lib
need(lib.VERSION==a['dependency_sha256'],'Dependency mismatch')
import torch
need(torch.cuda.is_available(),'CUDA unavailable. Enable GPU and check the session files.')
import transformers
import torch.nn.functional as F
device='cuda:0'
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
env=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,
         cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),
         device=device,device_count=torch.cuda.device_count(),precision='FP32',tf32=False)
print('GPU runtime',env)
for k in ('torch','transformers','python'):
    if a['environment'][k]!=env[k]:print('RUNTIME CHANGE from inventory',k,a['environment'][k],env[k])
print('Free disk GiB',round(shutil.disk_usage(D).free/2**30,2))
# Only the historical adaptation tile for split 003. No test scoring.
pair=tuple(c['selection']['003'][0])
need(list(pair)==lib.C['historical_tiles'][str(seed)][0][:2] and pair[0] in lib.C['adapt'],'Wrong adaptation tile')
X,Y=lib.tile(root,pair)
ref,=[r for r in rows(D/'E14_03_selection/E14_03_frames.csv') if (r['scene'],r['frame'])==pair]
need(hashlib.sha256(X.tobytes()).hexdigest()==ref['image_sha256'],'Tile changed')
need([int((Y==i).sum()) for i in range(3)]==[int(ref[k]) for k in ['background','crop','weed']],'Label support mismatch')
need(X.shape==(5,360,480) and str(X.dtype)=='float32' and (Y>=0).any(),'Invalid tile')
print('Smoke tile',pair,'valid',ref['valid'],'weed',ref['weed'])
expected={'no_llr':24401155,'raw_msi':24607827,'f1':24608739,'raw_rgb_nir':24607827}
manifest=rows(D/'E14_01_inventory/E14_01_verified_checkpoints.csv')
refs={(int(x['part']),x['arm']):x for x in manifest}
jobs=[j for j in lib.jobs('zero') if j['seed']==seed]
need(len(jobs)==len(refs)==len(manifest)==16,'Coverage')
def test(j):
    arm=j['arm']; part=j['part']; entry=refs[part,arm]
    torch.manual_seed(lib.C['sampling_seed']+seed)
    torch.cuda.reset_peak_memory_stats(0)
    source,h,flags=lib.checkpoint(Path(a['e1_root']),Path(a['checkpoint_root']),j)
    need(h==entry['sha256'] and lib.digest(flags)==entry['flags_sha256'],'Checkpoint or flags mismatch')
    model=lib.build(source,flags,device,h)
    params=sum(p.numel() for p in model.parameters())
    need(params==expected[arm],arm+' parameter count')
    with torch.inference_mode():
        z=lib.forward(model,X,device)
        need(z.dtype==torch.float32,'Expected FP32')
        lo,hi=z.min().item(),z.max().item()
    del z
    backward=part==a['fewshot_part']
    loss_value=None;ng=0
    if backward:
        model.train()
        for par in model.parameters():par.requires_grad_(True)
        pred=lib.forward(model,X,device)
        loss=F.cross_entropy(pred,torch.from_numpy(Y[None]).to(device),ignore_index=-1)
        need(torch.isfinite(loss).item(),'Invalid loss')
        loss.backward()
        gs=[p.grad for p in model.parameters() if p.grad is not None]
        ng=len(gs)
        need(ng and torch.stack([torch.isfinite(g).all() for g in gs]).all().item(),'Invalid gradients')
        loss_value=loss.item()
    torch.cuda.synchronize()
    return dict(account=account,seed=seed,part=part,arm=arm,checkpoint_sha256=h,params=params,
        strict_load=True,forward_pass=True,logit_min=lo,logit_max=hi,backward_tested=backward,
        gradient_tensors=ng,loss=loss_value,peak_allocated_MiB=torch.cuda.max_memory_allocated(0)/2**20)
results=[]
for i,j in enumerate(jobs,1):
    print(f"[{i}/16] part {j['part']} {j['arm']}",flush=True)
    gc.collect();torch.cuda.empty_cache()
    row=test(j);results.append(row)
    print('PASS strict + forward', '+ backward' if row['backward_tested'] else '',round(row['peak_allocated_MiB'],1),'MiB')
need(sum(r['backward_tested'] for r in results)==4,'Backward coverage')
table=out/'E14_04_smoke.csv'
with table.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
result=dict(status='PASS',account=account,seed=seed,protocol=protocol,previous_report_sha256=prev,
    environment=env,parts=a['parts'],fewshot_part=a['fewshot_part'],strict_loads=16,forward_passes=16,
    backward_passes=4,optimizer_updates=0,test_evaluations=0,smoke_tile=pair,elapsed_seconds=time.monotonic()-start,
    outputs={p.name:sha(p) for p in [table,Path(__file__)]})
report=out/'E14_04_PASS.json'
tmp=report.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(report)
print('Report:',report,'SHA-256:',sha(report))
print('Elapsed seconds',round(result['elapsed_seconds'],1))
