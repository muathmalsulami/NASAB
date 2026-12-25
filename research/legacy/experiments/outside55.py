from dev40 import *
from relate36 import words
from concurrent.futures import ProcessPoolExecutor
import json
import os
@lru_cache(1024)
def signature55(a,b):
    old=set(a.splitlines());new=set(b.splitlines())
    return (words(b' '.join(old^new)),words(a+b'\n'+b))
def describe55(cache,paths,revs,mid,primary):
    focus=[p.encode() for p in paths]
    changed=[]
    for d in dirs({'paths':paths})[0]:
        omit={p[len(d)+bool(d):].split('/')[0].encode() for p in paths if not d or p.startswith(d+'/')}
        current,prior,*others=[cache[q+':'+d][1] for q in revs]
        parent=cache[mid+':'+d][1] if mid else None
        for name in (current.keys()|prior.keys())-omit:
            a,b=current.get(name),prior.get(name)
            if a==b:continue
            other=[t.get(name) for t in others]
            label=-1
            if parent is not None:label=int(parent.get(name)!=b)
            path=(d.encode()+b'/' if d else b'')+name
            changed.append((path,[int((a or b)[0]==b'40000'),a is None,b is None,other.count(a),other.count(b),len(set(other)),other.count(None)],label))
    if not changed:return np.empty((0,42),np.float16)
    changed=sorted(changed,key=lambda z:sha(z[0]))[:16]
    wa,wb=map(words,focus)
    (da,sa),(db,sb)=[signature55(x,y) for x,y in zip(primary[:2],primary[2:])]
    folders=[x.rpartition(b'/')[0] for x in focus]
    bags=[words(p) for p,_,_ in changed]
    bag=Counter(t for u in bags for t in u)
    roots=Counter(p.rpartition(b'/')[0] for p,_,_ in changed)
    rows=[]
    for (path,state,label),terms in zip(changed,bags):
        folder,_,name=path.rpartition(b'/')
        suffix=name.rpartition(b'.')[2].lower()
        s=path.lower()
        vec=[label,*state,folder==b'',folders.count(folder),log1p(roots[folder]),log1p(len(roots)),log1p(len(changed)),
             b'test' in s,b'doc' in s,b'example' in s,name.startswith(b'.'),name==b'__init__.py',suffix==b'py',suffix in (b'txt',b'md',b'rst'),
             suffix in (b'toml',b'ini',b'yml',b'yaml',b'json'),any(w in s for w in (b'release',b'history',b'changelog',b'version')),name.startswith((b'setup',b'pyproject',b'requirements',b'README')),
             log1p(len(terms)),log1p(sum(bag[t]>1 for t in terms)),s.count(b'/')]
        for a,b in ((wa,wb),(da,db),(sa,sb)):
            both=(a&b)&terms;common=(a|b)&terms
            vec.extend([log1p(len(both)),log1p(len(common)),len(common)/max(1,len(terms)),min(len(a&terms),len(b&terms)),log1p(len(terms-common))])
        vec.append(len(set(terms)-wa-wb-da-db-sa-sb))
        rows.append(vec)
    return np.array(rows,np.float16).reshape(-1,42)
def work55(job):
    n,items=job
    root=ROOT/sha(n.encode())[:16]
    if not items:return []
    keys=[q+':'+d for _,paths,revs,mid,_ in items for d in dirs({'paths':paths})[0] for q in revs]
    cache={};tables(root,keys,cache)
    raw=batch(root,sorted({h for *_,ids in items for h in ids}))
    return [(i,describe55(cache,paths,revs,mid,[raw[v] for v in ids])) for i,paths,revs,mid,ids in items]
def save55(pool,t,jobs):
    path=R/f'outside55_{t}.npz'
    if path.exists():return
    out=sorted(u for a in pool.map(work55,jobs) for u in a)
    assert all(i==j for j,(i,_) in enumerate(out))
    z=np.concatenate([v for i,v in out]);n=np.array([len(v) for i,v in out])
    assert np.all(z[:,0]==-1) if not str(t).startswith('train') else np.all(z[:,0]>=0)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,size=n,data=z)
    tmp.replace(path)
    print(t,len(n),z.shape,flush=True)
def pre55(pool):
    source=[json.loads(line) for line in open(R/'large52.jsonl')]
    for j in range(34):
        jobs=[];index=0
        for name,rows in source[150*j:150*(j+1)]:
            items=[]
            for paths,hist,ids in rows:
                for u in (1,2):
                    items.append((index,paths,[ids[0]]+ids[u:u+4],ids[1],hist[0]+hist[u]))
                    index+=1
            if items:jobs.append((name,items))
        save55(pool,f'train{j}',jobs)
def panels55(pool):
    for t in VALID:
        jobs=defaultdict(list);r=rows36(t)
        x=np.load(R/f'graphs41_{t}.npz')['x']
        for i,row in enumerate(r):
            if x[i,330]!=0:continue
            k=candidate(row)
            j=row['ids'].index(k)
            jobs[row['repo']].append((i,row['paths'],[row['commit'],k]+[v for v in row['ids'] if v!=k],None,row['blobs'][:2]+row['blobs'][2+2*j:4+2*j]))
        assert sum(map(len,jobs.values()))==len(r)
        save55(pool,t,jobs.items())
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        panels55(pool)
        pre55(pool)
