from functools import lru_cache
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from cases12 import Path,batch,sha
from rapidfuzz.distance import Levenshtein
import json,re,math
import numpy as np
from bisect import bisect_left
ROOT=Path('../../work/git12')
R=Path('results')
@lru_cache(4096)
def lines56(b):return b.splitlines()
@lru_cache(8192)
def diff56(c,v):
    if c==v:return {}
    a=lines56(c);b=lines56(v)
    groups=defaultdict(list)
    for tag,i,j in Levenshtein.editops(a,b):
        k=i*2+(tag!='insert')
        groups[k].append(None if tag=='delete' else b[j])
    return {k:tuple(v) for k,v in groups.items()}
def nearest(pos,points):
    if not points:return 8192
    idx=bisect_left(points,pos)
    return min(abs(points[i]-pos) for i in [max(idx-1,0),min(idx,len(points)-1)])
@lru_cache(8192)
def heat(c,q,refs):
    present=diff56(c,q)
    other=[diff56(c,v) for v in refs]
    positions=sorted(set().union(*other))
    lines=lines56(c)
    count=sum(map(bool,other))
    def volatility(k):
        seen={v.get(k) for v in other}
        return len(seen-{None}),sum(k in v for v in other),present.get(k) in seen
    hist=[volatility(k)[0] for k in positions]
    features=[count,len(set(refs)),math.log1p(len(positions)),math.log1p(len(present)),
              sum(k>1 for k in hist)/(1+len(hist)),sum(k==3 for k in hist)/(1+len(hist)),
              math.log1p(sum(hist)),len(positions)/max(1,len(lines))]
    vals=[]
    for k in present:
        n,hit,back=volatility(k)
        gap=nearest(k,positions)
        original=lines[k//2] if k%2 else b''
        incoming=b'\n'.join(x or b'' for x in present[k])
        old=re.findall(rb'\w+|[^\w\s]',original)
        new=re.findall(rb'\w+|[^\w\s]',incoming)
        changes=Levenshtein.distance(old,new)
        vals.append([n,hit,back,math.log1p(gap),gap<=3,gap<=12,math.log1p(changes),
            math.log1p(Levenshtein.distance(original,incoming)),math.log1p(len(old)+len(new)),len(original)==len(incoming),
            int(k%2==0),int(not incoming),int(k<32),int(k>=len(lines)*2-20),
            original.lstrip().startswith((b'import ',b'from ')) or incoming.lstrip().startswith((b'import ',b'from ')),
            int(changes<=2 and n>0),int(n>1 and not back),sum(abs(k-p)<=4 for p in positions[max(0,bisect_left(positions,k)-5):bisect_left(positions,k)+5])])
    a=np.array(vals or [[0]*18],float)
    for func in (np.mean,np.min,np.max):features.extend(func(a,0))
    features.extend([math.log1p(sum(a[:,0]>0)),math.log1p(sum(a[:,0]==0)),math.log1p(sum(a[:,1]>1)),math.log1p(sum(a[:,2]>0)),math.log1p(sum(a[:,4]==0))])
    return features
def work56(job):
    n,items=job
    raw=batch(ROOT/sha(n.encode())[:16],sorted({v for i,snaps in items for s in snaps for v in s}))
    out=[]
    for i,snaps in items:
        f=[]
        for seq in zip(*snaps):
            q,c,*rest=[raw[h] for h in seq]
            f.append(heat(c,q,tuple(sorted(rest))))
        out.append((i,np.sort(f,0).ravel()))
    return out
def generate56(jobs,pool,t):
    path=R/f'hot56_{t}.npz'
    if path.exists():return
    out=sorted(v for a in pool.map(work56,jobs) for v in a)
    assert all(i==j for i,(j,f) in enumerate(out))
    x=np.stack([f for i,f in out]).astype('f')
    np.savez_compressed(path,x=x)
    print(t,x.shape,flush=True)
def training(pool):
    sources=[json.loads(line) for line in open(R/'large52.jsonl')]
    for j in range(34):
        jobs=[];idx=0
        for name,data in sources[150*j:150*j+150]:
            rows=[]
            for p,h,ids in data:
                for k in (1,2):
                    rows.append((idx,h[:1]+h[k:k+4]))
                    idx+=1
            if data:jobs.append((name,rows))
        generate56(jobs,pool,f'train{j}')
if __name__=='__main__':
    from dev40 import VALID,rows36,candidate,TRAIN,learn33
    learn33.init()
    with ProcessPoolExecutor(5) as pool:
        for t in (*VALID,*TRAIN,4,7):
            jobs=defaultdict(list)
            for i,r in enumerate(rows36(t)):
                k=r['ids'].index(candidate(r))
                ordered=[-1,k]+[j for j in range(4) if j!=k]
                jobs[r['repo']].append((i,[r['blobs'][2*j+2:2*j+4] for j in ordered]))
            generate56(jobs.items(),pool,t)
        training(pool)
