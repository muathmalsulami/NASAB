from cases12 import batch,sha,Path
from functools import lru_cache
from collections import Counter,defaultdict
from rapidfuzz.distance import Levenshtein as L
from concurrent.futures import ProcessPoolExecutor
from math import log1p
import numpy as np,json,re,sys
R=Path('results')
ROOT=Path('../../work/git12')
PAT=re.compile(rb'[a-zA-Z_]\w*|\d+|[^\w\s]')
@lru_cache(1536)
def tokens(b):
    ls=b.splitlines()
    ts=[PAT.findall(s)+[b'\n'] for s in ls]
    off=[0]
    for t in ts:off.append(off[-1]+len(t))
    flat=tuple(v for t in ts for v in t)
    return ls,flat,off,Counter(flat)
@lru_cache(3072)
def edits(a,b):
    x,u,off,_=tokens(a);y,v,oth,_=tokens(b)
    result=[]
    for op,i,j,k,l in L.opcodes(x,y):
        if op=='equal':continue
        s,t=off[i],oth[k]
        for z,h,g,p,q in L.opcodes(u[s:off[j]],v[t:oth[l]]):
            if z!='equal':result.append((s+h,s+g,t+p,t+q))
    return result
def kind(t):
    if t==b'\n':return 0
    if t.isdigit():return 1
    if not t.replace(b'_',b'a').isalnum():return 2
    if t in b'def class import from if else for in return self None True False'.split():return 3
    return 4+int(t.isupper())+2*int(b'_' in t)
@lru_cache(2048)
def spans(a,b):
    x,u,o,cu=tokens(a);y,v,p,cv=tokens(b)
    ops=edits(a,b)
    out=[]
    for n,(i,j,k,l) in enumerate(ops):
        left,right=u[i:j],v[k:l]
        prev=ops[n-1] if n else None
        nxt=ops[n+1] if n+1<len(ops) else None
        sig=(left,right)
        keys=[{sig},{(u[max(0,i-1):i],sig,u[j:j+1])},
              {(tuple(map(kind,left[:32])),tuple(map(kind,right[:32])))},
              {(s,w) for s,seq in enumerate(sig) for w in seq if kind(w)>=4},
              {w for seq in sig for w in seq if kind(w)>=4},
              {(s,w) for s,seq in enumerate(sig) for w in seq if kind(w)<4},
              {(s,w.lower()) for s,seq in enumerate(sig) for v0 in seq for w in re.findall(rb'[A-Z]?[a-z]{2,}',v0)},
              set(u[max(0,i-3):i]+u[j:j+3])-{b'\n'}]
        f=[len(ops),i,len(u)-j,n,len(ops)-1-n,i-prev[1] if prev else len(u),nxt[0]-j if nxt else len(u)-j,
           prev is not None and b'\n' not in u[prev[1]:i],nxt is not None and b'\n' not in u[j:nxt[0]],
           i/max(1,len(u)),len(x),len(y)]
        for seq,c,d in ((left,cu,cv),(right,cv,cu)):
            f.extend([len(seq),len(set(seq)),sum(map(len,seq)),sum(c[w]==1 for w in seq),sum(not d[w] for w in seq),
                      sum(d[w] for w in seq),*[sum(kind(w)==j0 for w in seq) for j0 in range(8)]])
        out.append((f,keys,(i,j,k,l)))
    return out
def describe(old,new,mid=None):
    arms=[spans(a,b) for a,b in zip(old,new)]
    bags=[[Counter(v for _,keys,_ in arm for v in keys[h]) for h in range(8)] for arm in arms]
    arr=np.zeros((2,20,80),np.float32)
    labels=np.full((2,20),-1,np.float32)
    for side,arm in enumerate(arms):
        if mid:
            deleted={i for h,j,_,_ in edits(old[side],mid[side]) for i in range(h,j)}
            added={i for _,_,h,j in edits(mid[side],new[side]) for i in range(h,j)}
        order=range(len(arm)) if len(arm)<=20 else np.linspace(0,len(arm)-1,20,dtype=int)
        for n,idx in enumerate(order):
            f,keys,(i,j,k,l)=arm[idx]
            feats=f.copy()
            for h,terms in enumerate(keys):
                a,b=bags[side][h],bags[1-side][h]
                hit=sum(w in b for w in terms)
                feats.extend([len(terms),hit,sum(a[w]>1 for w in terms),sum(a[w]==1 and not b[w] for w in terms),hit/max(1,len(terms))])
            arr[side,n]=[log1p(x) for x in feats]
            if mid:
                labels[side,n]=(sum(m in deleted for m in range(i,j))+sum(m not in added for m in range(k,l)))/(j-i+l-k)
    return arr,labels
def run(job):
    name,items=job
    b=batch(ROOT/sha(name.encode())[:16],sorted({h for i,ls in items for h in ls}))
    out=[]
    for i,ls in items:
        raw=[b[h] for h in ls]
        out.append((i,*describe(raw[2:4],raw[:2],raw[4:])))
    return out
def save(pool,t,jobs):
    dest=R/f'micro98_{t}.npz'
    if dest.exists():return
    items=sorted(v for g in pool.map(run,jobs) for v in g)
    assert [v[0] for v in items]==list(range(len(items)))
    x=np.stack([v[1] for v in items]).astype(np.float16)
    y=np.stack([v[2] for v in items]).astype(np.float16)
    assert np.isfinite(x).all()
    if not str(t).startswith('train'):assert (y==-1).all()
    else:assert (y[::2]<=0).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x,y=y);tmp.replace(dest)
    print(t,len(items),flush=True)
def paneljobs(rows):
    from dev40 import candidate
    jobs=defaultdict(list)
    for i,r in enumerate(rows):
        j=r['ids'].index(candidate(r))
        jobs[r['repo']].append((i,r['blobs'][:2]+r['blobs'][2+2*j:4+2*j]))
    return jobs.items()
if __name__=='__main__':
    from dev40 import VALID,TRAIN,rows36,learn33
    with ProcessPoolExecutor(7) as pool:
        source=[json.loads(line) for line in open(R/'large52.jsonl')]
        for j in range(34):
            jobs=[];i=0
            for name,data in source[150*j:150*j+150]:
                items=[]
                for paths,hist,ids in data:
                    for gap in (1,2):
                        items.append((i,hist[0]+hist[gap]+hist[1]));i+=1
                if items:jobs.append((name,items))
            save(pool,f'train{j}',jobs)
        for t in VALID:save(pool,t,paneljobs(rows36(t)))
        learn33.init()
        for t in TRAIN:save(pool,t,paneljobs(rows36(t)))
