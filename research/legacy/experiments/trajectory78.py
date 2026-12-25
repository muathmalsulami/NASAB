from episodes76 import edges
from dev40 import *
from relate36 import words
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
@lru_cache(16384)
def role78(path):
    s=path.lower()
    name=s.rsplit(b'/',1)[-1]
    return np.array([b'test' in s,b'doc' in s,b'example' in s,b'demo' in s,b'config' in s,
        b'setup' in s, b'requirement' in s,b'version' in s,b'change' in s,b'release' in s,
        name.startswith(b'.'),name.startswith(b'readme'),name==b'__init__.py',
        name.endswith(b'.py'),name.endswith((b'.rst',b'.md',b'.txt')),
        name.endswith((b'.ini',b'.toml',b'.json',b'.cfg',b'.yaml',b'.yml')),
        b'/' not in path, name.startswith(b'__'), b'lock' in s],float),words(path)
def observe78(paths,ids,cache):
    focus=[words(v.encode()) for v in paths]
    parents={v.rpartition('/')[0] for v in paths}
    allroles=[]
    for d in dirs(dict(paths=paths))[0]:
        omit={v[len(d)+bool(d):].split('/')[0].encode() for v in paths if not d or v.startswith(d+'/')}
        views=[cache[v+':'+d][1] for v in ids]
        for f in set().union(*views)-omit:
            seq=[view.get(f) for view in views]
            unique=len(set(seq))
            if unique<=1:continue
            directory=any(x and x[0]==b'40000' for x in seq)
            path=(d.encode()+b'/' if d else b'')+f
            role,keys=role78(path)
            a,b=focus
            meta=[d in parents,directory,unique==2,unique==3,unique>=4,None in seq,len(keys),
                  len(keys&(a|b)),len(keys&a&b),len(keys-a-b)]
            flags=np.array([seq[u]!=seq[v] for u,v in edges],float)
            exclusive=np.array([min(seq.count(seq[u]),seq.count(seq[v]))==1 for u,v in edges],float)
            absent=np.array([not seq[u] or not seq[v] for u,v in edges],float)
            allroles.append((np.r_[role,meta],flags,exclusive,absent,keys,d))
    if not allroles:return np.zeros((10,47))
    roles,flags,exclusive,absent,keys,folders=zip(*allroles)
    roles=np.stack(roles)
    mask=np.stack(flags).T
    counts=mask@roles
    singles=(mask*np.stack(exclusive).T)@roles[:,[0,1,13,19,20,26]]
    created=(mask*np.stack(absent).T)@roles[:,[0,1,13,19,20,26]]
    stats=[]
    for row in mask:
        selected=np.flatnonzero(row)
        same=Counter(folders[j] for j in selected)
        tokens=Counter(k for j in selected for k in keys[j])
        stats.append([len(same),max(same.values(),default=0),len(tokens),sum(v>1 for v in tokens.values()),
                     sum(not any(tokens[k]>1 for k in keys[j]) for j in selected),max(tokens.values(),default=0)])
    return np.log1p(np.c_[counts,singles,created,stats])
def work78(job):
    n,items=job
    cache={}
    tables(ROOT/sha(n.encode())[:16],[v+':'+d for _,paths,ids in items for d in dirs(dict(paths=paths))[0] for v in ids],cache)
    return [(i,observe78(paths,ids,cache)) for i,paths,ids in items]
def generate78(pool,t,jobs):
    path=R/f'trajectory78_{t}.npz'
    if path.exists():return
    data=sorted(v for a in pool.map(work78,jobs) for v in a)
    assert all(i==j for j,(i,v) in enumerate(data))
    x=np.stack([v for i,v in data]).astype(np.float16)
    assert x.shape==(len(data),10,47)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x);tmp.replace(path)
    print(t,len(x),flush=True)
if __name__=='__main__':
    learn33.init()
    with ProcessPoolExecutor(6) as pool:
        for t in (*VALID,*TRAIN):
            jobs=defaultdict(list)
            for i,row in enumerate(rows36(t)):
                k=candidate(row)
                jobs[row['repo']].append((i,row['paths'],[row['commit'],k]+[v for v in row['ids'] if v!=k]))
            generate78(pool,t,jobs.items())
        source=[json.loads(line) for line in open(R/'large52.jsonl')]
        for j in range(34):
            jobs=[];i=0
            for name,data in source[150*j:150*j+150]:
                items=[]
                for paths,hist,ids in data:
                    for gap in (1,2):
                        items.append((i,paths,[ids[0]]+ids[gap:gap+4]));i+=1
                if items:jobs.append((name,items))
            generate78(pool,f'train{j}',jobs)
