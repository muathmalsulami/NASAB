from fit35 import *
import re
from rapidfuzz.distance import Levenshtein
from functools import lru_cache
from math import log1p
TOKEN=re.compile(rb'[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s\w]|\n[ \t]*')
@lru_cache(4096)
def tokenize(raw):return TOKEN.findall(raw)
@lru_cache(4096)
def changes(a,b):
    left=tokenize(a);right=tokenize(b)
    out=[]
    for tag,i,j,k,l in Levenshtein.opcodes(left,right):
        if tag=='equal':continue
        before=tuple(left[i:j]);after=tuple(right[k:l])
        atoms={(v,w) for v,side in enumerate((before,after)) for w in side if len(w)>1 and w.strip()}
        scope=left[max(i-6,0):i]+left[j:j+6]
        surroundings={w for w in scope if len(w)>2 and w.strip()}
        out.append(((before,after),atoms,surroundings,max(j-i,l-k),i,len(left)))
    return out

def features(q,c):
    arms=[changes(a,b) for a,b in zip(c,q)]
    f=[]
    for kind in range(3):
        baskets=[]
        for arm in arms:
            bag=Counter()
            for edit in arm:
                bag.update([edit[0]] if kind==0 else edit[kind])
            baskets.append(bag)
        shared=baskets[0]&baskets[1]
        f.extend([log1p(len(shared)),log1p(sum(shared.values()))])
        cols=[]
        for i,arm in enumerate(arms):
            missing=[];once=[];linked=[]
            for e in arm:
                keys=[e[0]] if kind==0 else e[kind]
                if any(t in shared for t in keys):linked.append(e[4])
                else:
                    missing.append(e)
                    if not any(baskets[i][t]>1 for t in keys):once.append(e)
            n=sum(e[3] for e in arm)
            free=sum(e[3] for e in missing)
            dist=max((min(abs(e[4]-p) for p in linked) for e in missing),default=0) if linked and len(arm)<150 else 0
            cols.append([log1p(len(missing)),log1p(free),free/(1+n),log1p(sum(e[3] for e in once)),log1p(dist)])
        f.extend(np.sort(cols,axis=0).ravel())
    cols=[]
    for arm in arms:
        lengths=[e[3] for e in arm]
        span=[e[4] for e in arm]
        gaps=[b-a for a,b in zip(span,span[1:])]
        cols.append([log1p(len(arm)),log1p(sum(lengths)),log1p(max(lengths,default=0)),log1p(max(gaps,default=0)),log1p(sum(t>30 for t in gaps)),log1p(len(set(e[0] for e in arm))),log1p(sum(not e[1] for e in arm))])
    f.extend(np.sort(cols,axis=0).ravel())
    return f

def process(job):
    repo,group=job
    blobs=batch(ROOT/sha(repo.encode())[:16],sorted({v for i,keys,checks in group for v in keys}))
    out=[]
    for i,keys,checks in group:
        data=[blobs[b] for b in keys]
        assert list(map(sha,data))==checks
        out.append((i,features(data[:2],data[2:])))
    return out

def make(rows,tag):
    jobs=defaultdict(list)
    for i,t in enumerate(rows):
        k=t['ids'].index(candidate(t))
        ix=[0,1,2+2*k,3+2*k]
        jobs[t['repo']].append((i,[t['blobs'][j] for j in ix],[t['digests'][j] for j in ix]))
    with ThreadPoolExecutor(5) as pool:
        data=sorted(z for g in pool.map(process,jobs.items()) for z in g)
    np.savez_compressed(R/f'atomic36_{tag}.npz',x=np.stack([v for i,v in data]),digest=[sha(str(t['digests']).encode()) for t in rows])
    print(tag,len(rows),flush=True)
if __name__=='__main__':
    for i,r in enumerate(known()+[testrows()]):make(r,i)
    for tag in (*EXTRA,*DEV,'35','35b','35c'):make(hold30(tag),tag)
