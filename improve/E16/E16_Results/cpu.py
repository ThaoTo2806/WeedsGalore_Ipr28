from pathlib import Path
import json,csv,os,sys,math,itertools,functools,concurrent.futures
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
O=Path.cwd()
st=np.ones((3,3),bool)
methods=['CC','CC_area','watershed','watershed_area']
def params(method):
    return list(itertools.product([3,5,10] if method.endswith('_area') else [0],[1,2,3,4] if method.startswith('watershed') else [0]))
def count(mask,grid):
    if not mask.any():return np.zeros(len(grid),int)
    y,x=np.nonzero(mask)
    m=np.pad(mask[y.min():y.max()+1,x.min():x.max()+1],1)
    labels,n=ndi.label(m,st)
    areas={0:np.bincount(labels.ravel())[1:]}
    hs=sorted(set(h for _,h in grid if h))
    if hs:
        dist=ndi.distance_transform_edt(m)
        # Independent components share only zero background. Every component gets a marker.
        for h in hs:
            peaks=h_maxima(dist,h,footprint=st).astype(bool)&m
            marked=np.zeros(n+1,bool);marked[labels[peaks]]=True
            missing=np.flatnonzero(~marked[1:])+1
            if missing.size:
                if 'first' not in locals():
                    maximum=ndi.maximum(dist,labels,np.arange(1,n+1))
                    first=np.full(n+1,labels.size,int)
                    pos=np.flatnonzero(m & (dist==np.r_[0,maximum][labels]))
                    np.minimum.at(first,labels.ravel()[pos],pos)
                peaks.ravel()[first[missing]]=True
            seeds,num=ndi.label(peaks,st)
            assert num>=n
            if num==n:areas[h]=areas[0];continue
            parts=watershed(-dist,seeds,mask=m,connectivity=st,watershed_line=False)
            areas[h]=np.bincount(parts.ravel())[1:]
            assert areas[h].sum()==m.sum() and len(areas[h])==num
    return np.array([(areas[h]>=a).sum() for a,h in grid])
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=1));tmp.replace(p)
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def process(task):
    j,phase,locked=task
    key=j['key'];path=O/phase/(key+'.json')
    if path.exists():return json.loads(path.read_text())
    names=j[phase]
    grid=[v for m in methods for v in params(m)] if phase=='val' else [tuple(locked[m]) for m in methods]
    with np.load(O/'masks'/(key+'.npz')) as z:
        bits=z['bits']; allnames=z['names'].tolist()
        assert allnames==j['names'] and z['sha'].item()==j['checkpoint_sha256']
        mat=np.stack([count(np.unpackbits(bits[allnames.index(n)]).reshape(600,600).astype(bool),grid) for n in names])
    truth=np.array([j['gt'][n] for n in names])
    header={k:j[k] for k in ['arm','seed','fold','key']}
    if phase=='val':
        costs=np.abs(mat-truth[:,None]).sum(0)
        result=[dict(**header,method=m,area=a,h=h,abs_sum=int(costs[grid.index((a,h))]),images=len(names)) for m in methods for a,h in params(m)]
    else:
        result=[dict(**header,method=m,area=grid[l][0],h=grid[l][1],name=n,date=n[:10],gt=int(truth[i]),pred=int(mat[i,l])) for i,n in enumerate(names) for l,m in enumerate(methods)]
    save(path,result)
    return result
if __name__=='__main__':
    jobs=json.loads((O/'setup.json').read_text())['jobs']
    locked={}
    for phase in ['val','test']:
        rows=[]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
            for i,batch in enumerate(pool.map(process,[(j,phase,locked.get(j['key'])) for j in jobs]),1):
                rows+=batch
                if i%7==0:print(phase,i,'/140',flush=True)
        if phase=='val':
            assert len(rows)==140*20
            table(O/'validation_grid.csv',rows)
            best=[]
            for j in jobs:
                key=j['key'];locked[key]={}
                for m in methods:
                    row=min((v for v in rows if v['key']==key and v['method']==m),key=lambda v:(v['abs_sum'],v['area'],v['h']))
                    locked[key][m]=[row['area'],row['h']];best.append(row)
            lock=O/'locked.json'
            if lock.exists():assert json.loads(lock.read_text())==locked
            else:save(lock,locked)
            table(O/'chosen.csv',best)
            print('PASS locked validation choices before test scoring')
        else:
            assert len(rows)==21840
            table(O/'test_counts.csv',rows)
