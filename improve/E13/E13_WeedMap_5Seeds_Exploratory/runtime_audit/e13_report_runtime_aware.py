"""Verify complete E13 evidence; export seed-level and paired bootstrap CSVs."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from e13_common import C, VERSION, check, digest, jobs, key, metrics, read, sha, write

METRICS = ('IoU_weed','mIoU','IoU_crop','IoU_bg','WeedF1','WeedRecall','WeedPrecision')

def interval(values):
    """Exhaustive percentile bootstrap over five paired source seeds."""
    v = np.asarray(values, dtype=float)
    check(v.shape==(5,) and np.isfinite(v).all(), 'Expected five finite seed values')
    idx = np.asarray(list(itertools.product(range(5),repeat=5)))
    lo,hi = np.percentile(v[idx].mean(axis=1),[2.5,97.5])
    return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),ci_low=float(lo),ci_high=float(hi))

def verify_eval(ev, scene):
    n,*gt = C['scene_support'][scene]
    check(len(ev['frames'])==n and all(p.startswith(scene+'/') for p in ev['frames']),
          'Frame coverage mismatch')
    arr = np.asarray(list(ev['frames'].values()))
    check(arr.shape==(n,3,3) and np.issubdtype(arr.dtype,np.integer)
          and (arr>=0).all(), 'Bad confusion counts')
    cm = arr.sum(axis=0)
    check(cm.tolist()==ev['cm'] and cm.sum(axis=1).tolist()==gt, 'Confusion/support mismatch')
    check(metrics(cm)==ev['metrics'], 'Metric mismatch')
    return {p:np.asarray(m).sum(axis=1).tolist() for p,m in ev['frames'].items()}

def load_runs(out):
    records={}
    test_hash=None
    frame_gt=None
    selections={}
    adaptation_hash=None
    runtime=None
    for j in itertools.chain(jobs('zero'),jobs('few')):
        path=out/'runs'/(key(j)+'.json')
        check(path.is_file(), f'Missing {path}')
        d=json.loads(read(path))
        check(d.pop('sha256')==digest(d), f'Corrupt record {path}')
        info=d['info']
        check(info['job']==j and info['protocol']==VERSION, f'Job/protocol mismatch {path}')
        check(len(info['checkpoint'])==64, 'Missing checkpoint hash')
        if runtime is None:
            runtime=info['runtime'][:2]
        expected_runtime = {
            0: ['2.11.0+cu128', '4.45.2', 'cuda:0'],
            1: ['2.11.0+cu130', '4.45.2', 'cuda:0'],
            2: ['2.11.0+cu128', '4.45.2', 'cuda:0'],
            3: ['2.11.0+cu130', '4.45.2', 'cuda:0'],
            4: ['2.11.0+cu130', '4.45.2', 'cuda:0']
        }
        check(
            info['runtime'] == expected_runtime[j['seed']],
            'Unexpected within-seed runtime'
        )
        th=info['data'][C['test']]
        gt=verify_eval(d['test'],C['test'])
        if test_hash is None:
            test_hash,frame_gt=th,gt
        check(test_hash==th and frame_gt==gt, 'Unequal test dataset/support')
        arm,seed,fold,k=(j[f] for f in ('arm','seed','fold','budget'))
        if k:
            ref=records[(arm,seed,fold,0)]['info']
            check(info['checkpoint']==ref['checkpoint'] and info['flags']==ref['flags'],
                  'Few-shot initialization differs from matched zero-shot')
            if adaptation_hash is None:
                adaptation_hash=info['data']
            check(info['data']==adaptation_hash,'Unequal adaptation/validation data')
            tiles=info['tiles']
            check(len(tiles)==k and len({tuple(p) for p in tiles})==k and
                  all(p[0] in C['adapt'] for p in tiles),'Invalid tile selection')
            check(tiles[:min(k,5)]==[r[:2] for r in C['historical_tiles'][str(seed)][:min(k,5)]],
                  'Historical few-shot selection mismatch')
            prev=selections.setdefault((seed,k),tiles)
            check(prev==tiles,'Different training tiles across arms')
            a=d['adaptation']
            check(a['steps']==C['steps'] and a['checkpoint_rule']==C['checkpoint_rule']
                  and len(a['loss'])==C['steps'] and np.isfinite(a['loss']).all()
                  and len(a['visits'])==C['steps'] and all(0<=i<k for i in a['visits'])
                  and len(a['label_counts'])==k, 'Adaptation trace incomplete')
            verify_eval(a['validation'], C['validation'])
        else:
            check(info['tiles']==[] and d['adaptation']=={}, 'Zero-shot modified')
        records[(arm,seed,fold,k)]=d
    for seed in C['seeds']:
        for k1,k2 in zip(C['budgets'],C['budgets'][1:]):
            check(selections[seed,k2][:k1]==selections[seed,k1], 'Non-nested budgets')
    return records

def save_csv(path,rows):
    check(bool(rows),f'No rows for {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def report(out):
    rec=load_runs(out)
    dest=out/'report';dest.mkdir(parents=True,exist_ok=True)
    raw=[]
    for (arm,seed,fold,k),d in rec.items():
        counts=np.asarray(d['adaptation'].get('label_counts',[]))
        lab=counts.sum(axis=0).tolist() if k else [0,0,0]
        raw.append(dict(arm=arm,seed=seed,fold=fold,budget=k,
                        checkpoint=d['info']['checkpoint'],
                        train_valid_pixels=sum(lab),train_weed_pixels=lab[2],
                        **{m:d['test']['metrics'].get(m) for m in METRICS}))
    # Macro average the four source folds within each paired seed, never pretend
    # the 20 source checkpoints or the 204 test tiles are independent replicates.
    seedrows=[]; series={}
    for arm in C['arms']:
        for scope,ks in [('zero_four_source_folds',[0]),('fixed_source_fold',[0,*C['budgets']])]:
            for k in ks:
                for seed in C['seeds']:
                    folds=C['folds'] if scope=='zero_four_source_folds' else [C['fewshot_fold']]
                    vals=[rec[arm,seed,f,k]['test']['metrics'] for f in folds]
                    row=dict(scope=scope,arm=arm,budget=k,seed=seed)
                    for m in METRICS:
                        v=[r.get(m) for r in vals]
                        row[m]=float(np.mean(v)) if all(x is not None for x in v) else None
                        series.setdefault((scope,arm,k,m),[]).append(row[m])
                    seedrows.append(row)
    summary=[];paired=[]
    for (scope,arm,k,m),v in series.items():
        if all(x is not None for x in v):
            summary.append(dict(scope=scope,arm=arm,budget=k,metric=m,n_seeds=5,**interval(v)))
    def compare(scope,arm,k,ref,rk,m):
        a,b=series[scope,arm,k,m],series[scope,ref,rk,m]
        if all(v is not None for v in a+b):
            d=np.array(a)-np.array(b)
            paired.append(dict(scope=scope,arm=arm,budget=k,reference=ref,reference_budget=rk,
                               metric=m,better_seeds=int((d>0).sum()),**interval(d)))
    for scope,ks in [('zero_four_source_folds',[0]),('fixed_source_fold',[0,*C['budgets']])]:
        for k in ks:
            for arm,ref in itertools.combinations(C['arms'],2):
                for m in METRICS: compare(scope,arm,k,ref,k,m)
    for arm in C['arms']:
        for k,rk in itertools.combinations([0,*C['budgets']],2):
            for m in METRICS: compare('fixed_source_fold',arm,rk,arm,k,m)
    for name,rows in [('per_run.csv',raw),('by_seed.csv',seedrows),
                      ('summary.csv',summary),('paired_contrasts.csv',paired)]:
        save_csv(dest/name,rows)
    report=dict(status='RUNTIME_AWARE_PASS',protocol=VERSION,zero_runs=sum(1 for j in jobs('zero')),
                fewshot_runs=sum(1 for j in jobs('few')),test_scene=C['test'],
                scope=C['prior_exposure'],bootstrap='3125 resamples of five paired seeds; fixed target scene; unadjusted exploratory 95% percentile CI',
                validation='Monitoring only; separate labeled scene 002, not included in train budget',
                undefined_metrics='Omitted from CI if any seed undefined; blank in CSV',
                outputs={p.name:sha(p) for p in sorted(dest.glob('*.csv'))},
                run_hashes={p.name:sha(p) for p in sorted((out/'runs').glob('*.json'))})
    write(dest/'E13_RUNTIME_AWARE_PASS.json',report)
    print('E13 RUNTIME-AWARE REPORT PASS',len(rec),'runs',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,default=Path('/kaggle/working/E13'))
    report(p.parse_args().out)
