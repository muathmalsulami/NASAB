from dev40 import *
from support36 import read36
from nasab.fragment30 import IGNORE
from concurrent.futures import ProcessPoolExecutor
CAP45=32768
N45=4
@lru_cache(2048)
def changes45(a,b):
    x=a.splitlines();y=b.splitlines()
    terms=[set() for _ in range(6)]
    seq=Levenshtein.editops(x,y)
    for op,i,j in seq[:512]:
        l=x[i].strip() if op!='insert' else b''
        r=y[j].strip() if op!='delete' else b''
        left,right=[set(re.findall(rb'[a-zA-Z_]\w{2,}',t))-IGNORE for t in (l,r)]
        terms[0].update((0,t) for t in left-right)
        terms[0].update((1,t) for t in right-left)
        terms[1].update(left|right)
        terms[2].update(t for t in (l,r) if len(t)>8)
        terms[3].add((l,r))
        for t in left^right:
            terms[4].update(w.lower() for w in re.findall(rb'[A-Z]?[a-z]{2,}|[A-Z]{2,}',t))
        terms[5].update(re.findall(rb'\d[\w.]*',l+b' '+r))
    return len(seq),terms
def bundle45(primary,side):
    heads=[changes45(l,r) for l,r in zip(primary[2:],primary[:2])]
    queries=[changes45(l,r) for l,r in side]
    result=[]
    for u,(size,terms) in enumerate(queries):
        f=[log1p(size),log1p(size)-log1p(sum(n for n,_ in heads))]
        for k,g in enumerate(terms):
            a,b=[h[k] for _,h in heads]
            rest=set().union(*(t[k] for j,(_,t) in enumerate(queries) if j!=u))
            hit=len(g&(a|b))
            f.extend([log1p(hit),log1p(len(g-(a|b))),hit/max(1,len(g)),hit/max(1,len(a|b)),
                      bool(g&a)+int(bool(g&b)),log1p(len(g&a&b)),log1p(len((g&rest)-(a|b)))])
        result.append(f)
    return np.concatenate([f(result,axis=0) for f in (np.min,np.mean,np.max)])
def walk45(job):
    repo,group=job
    p=ROOT/sha(repo.encode())[:16]
    cache={}
    tables(p,[rev+':'+d for i,r,k in group for rev in (r['commit'],k) for d in dirs(r)[0]],cache)
    cases=[]
    def add(d,q,c,omit,queue,files):
        for f in sorted((q.keys()|c.keys())-omit):
            a,b=q.get(f),c.get(f)
            if a==b:continue
            path=d+b'/'+f if d else f
            if a and b and a[0]==b[0]==b'40000':
                queue.append((path,a[1].hex(),b[1].hex()))
            elif all(v is None or v[0].startswith(b'100') for v in (b,a)) and f.lower().endswith((b'.py',b'.md',b'.rst',b'.txt',b'.toml',b'.yaml',b'.yml',b'.js',b'.ini',b'.cfg')):
                files[path]=tuple(v[1].hex() if v else '' for v in (b,a))
    for i,r,k in group:
        todo=deque();files={}
        for d in dirs(r)[0]:
            omit={v[len(d)+bool(d):].split('/')[0].encode() for v in r['paths'] if not d or v.startswith(d+'/')}
            add(d.encode(),cache[r['commit']+':'+d][1],cache[k+':'+d][1],omit,todo,files)
        j=r['ids'].index(k)
        cases.append((i,r['blobs'][:2]+r['blobs'][2+2*j:4+2*j],todo,files,[]))
    for level in range(DEPTH):
        keys=[h for _,_,q,_,_ in cases if q for h in q[0][1:]]
        if not keys:break
        tables(p,keys,cache)
        for i,bl,q,files,c in cases:
            if not q:continue
            d,a,b=q.popleft()
            na,left=cache[a];nb,right=cache[b]
            c.append(4096+min(SIZE,na)+min(SIZE,nb))
            if max(na,nb)>SIZE:
                q.clear();c[-1]=-c[-1];continue
            add(d,left,right,set(),q,files)
    plans=[]
    for i,bl,q,files,c in cases:
        names=sorted(files,key=lambda f:(not f.endswith(b'.py'),sha(f)))
        sources=[files[f] for f in names[:N45]] if not q and all(v>0 for v in c) else []
        plans.append((i,bl,sources,c+[0]*(DEPTH-len(c))))
    keys=sorted({h for _,_,sources,_ in plans for pair in sources for h in pair if h})
    sizes={}
    if keys:
        sizes=dict(zip(keys,map(int,subprocess.run(['git','-C',str(p),'cat-file','--batch-check=%(objectsize)'],
        input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout.splitlines()),strict=True))
    keep=sorted({h for h in keys if sizes[h]<=CAP45}|{h for _,bl,s,_ in plans if s for h in bl})
    raw=read36(p,keep) if keep else {}
    raw['']=b''
    out=[]
    for i,bl,sources,c in plans:
        prices=np.zeros(N45,int);data=np.zeros((N45,135),np.float32)
        valid=[]
        for j,source in enumerate(sources):
            prices[j]=sum(2048+min(CAP45,sizes[h]) for h in source if h)
            if all(h in raw for h in source):valid.append([raw[h] for h in source])
            data[j,:3]=[len(sources),j+1,len(valid)]
            if valid:data[j,3:]=bundle45([raw[h] for h in bl],valid)
        out.append((i,c,prices,data))
    return out
def generate45(t,pool):
    rows=rows36(t)
    jobs=defaultdict(list)
    for i,r in enumerate(rows):jobs[r['repo']].append((i,r,candidate(r)))
    data=sorted(x for a in pool.map(walk45,jobs.items()) for x in a)
    _,cost,prices,z=map(np.array,zip(*data))
    with np.load(R/f'branch40_{t}.npz') as f:
        assert f['digest'].tolist()==[sha(str(r['digests']).encode()) for r in rows]
        np.testing.assert_array_equal(cost,f['cost'])
    np.savez_compressed(R/f'witness45_{t}.npz',prices=prices,z=z,digest=[sha(str(r['digests']).encode()) for r in rows])
    print(t,len(rows),flush=True)
if __name__=='__main__':
    learn33.init()
    with ProcessPoolExecutor(5) as pool:
        for t in (*TRAIN,*VALID,4,7):generate45(t,pool)
