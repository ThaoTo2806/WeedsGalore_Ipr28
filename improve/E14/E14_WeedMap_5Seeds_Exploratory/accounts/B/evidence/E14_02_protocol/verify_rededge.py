from pathlib import Path
import sys,json
repo,data,out=map(Path,sys.argv[1:4])
sys.path.insert(0,str(repo/'src/scripts'))
import e13_common as c
if c.VERSION!=sys.argv[4]:raise RuntimeError('Dependency fingerprint changed')
scenes=sorted(c.SCENES)
groups,hashes=c.inventory(data,scenes)
if sum(map(len,groups.values()))!=970:raise RuntimeError('Wrong frame count')
meta=dict(scene_hashes=hashes,support=c.C['scene_support'],frames=groups,arms=c.C['arms'],folds=c.C['folds'],fewshot_fold=c.C['fewshot_fold'],sampling_seed=c.C['sampling_seed'],checkpoint_rule=c.C['checkpoint_rule'])
(out/'data.json').write_text(json.dumps(meta,indent=2))
