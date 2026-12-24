
import sys,json,hashlib,platform,importlib.metadata as md
from pathlib import Path
repo,inp,out=map(Path,sys.argv[1:4])
seed=int(sys.argv[4])
sys.path.insert(0,str(repo/'src/scripts'))
import e13_common as c
# E13 dependency fingerprint only, not a Git revision or E14 protocol lock.
if c.VERSION!='2fc5588b1b908002abdc10637cb3b9856e8255936b8ab1b7ab1fd98f7e9aabd6':
    raise RuntimeError('E13 model/loader/config contents differ. Review before comparing.')
print('PASS E13 dependency fingerprint',c.VERSION)
e1=repo/c.C['e1']
if not (e1/'training_metadata').is_dir():
    raise RuntimeError('Missing E1 training metadata: '+str(e1))
def version(k):
    try:return md.version(k)
    except md.PackageNotFoundError:return 'not installed'
env={k:version(k) for k in ['torch','transformers','numpy','Pillow']}
env['python']=platform.python_version()
print('Runtime inventory',env)
jobs=[j for j in c.jobs('zero') if j['seed']==seed]
if len(jobs)!=16:raise RuntimeError('Expected 16 jobs')
print('Physical checkpoint candidates',len(c.candidates(inp)))
rows=[];issues=[]
for j in jobs:
    try:
        (p,member),h,flags=c.checkpoint(e1,inp,j)
        rows.append(dict(**j,checkpoint=str(p),member=member,sha256=h,flags_sha256=c.digest(flags)))
        print('PASS',j['part'],j['arm'],h[:12])
    except Exception as exc:
        issues.append(dict(job=j,error=str(exc)))
        print('MISSING/INVALID',j['part'],j['arm'],exc)
(out/'probe.json').write_text(json.dumps(dict(environment=env,dependency_sha256=c.VERSION,
    lodo_config_sha256=c.sha(repo/'configs/lodo_q2.json'),e1_root=str(e1),rows=rows,issues=issues),indent=2))
