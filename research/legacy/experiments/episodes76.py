from hot56 import *
from style44 import TOK,IGNORE
from itertools import combinations
from math import log1p
edges=list(combinations(range(5),2))
@lru_cache(65536)
def line76(line):
    return tuple(TOK.findall(line[:800]))
@lru_cache(8192)
def effect76(a,b):
    l,r=lines56(a),lines56(b)
    z=Levenshtein.editops(l,r)
    stat=Counter()
    keys=[set() for _ in range(6)]
    pos=[]
    for op,i,j in list(z)[:96]:
        x=l[i] if op!='insert' else b''
        y=r[j] if op!='delete' else b''
        u,v=line76(x),line76(y)
        stat[op]+=1
        stat['format']+=u==v
        stat['comment']+=x.strip().startswith(b'#') or y.strip().startswith(b'#')
        stat['def']+=bool({b'def',b'class'}&set(u+v))
        stat['import']+=b'import' in u+v
        stat['literal']+=any(t.isdigit() or t in (b'"',b"'") for t in u+v)
        stat['blank']+=not (x+y).strip()
        stat['size']+=len(x)+len(y)
        stat['indent']+=abs(len(x)-len(x.lstrip())-len(y)+len(y.lstrip()))
        pos.append(i+j)
        keys[0].add((x.strip(),y.strip()))
        keys[1].update(t for t in u+v if t not in IGNORE and len(t)>1)
        for tag,s,t,p,q in Levenshtein.opcodes(u,v):
            if tag=='equal':continue
            stat['units']+=1
            stat['volume']+=t-s+q-p
            keys[2].add((u[s:t],v[p:q]))
            for sign,tokens in enumerate((u[s:t],v[p:q])):
                keys[3].update((sign,w) for w in tokens if len(w)>1 and w not in IGNORE)
                keys[4].update((sign,w) for w in tokens if w.isdigit() or w.isupper())
                keys[5].update((sign,w.lower()) for v0 in tokens for w in re.findall(rb'[A-Z]?[a-z]{3,}',v0))
    spaces=[j-i for i,j in zip(pos,pos[1:])]
    marks=[len(z),sum(i>4 for i in spaces),max(spaces,default=0),sum(spaces),*map(len,keys)]
    marks.extend(stat[k] for k in 'insert delete replace format comment def import literal blank size indent units volume'.split())
    return np.log1p(marks),keys
def feature76(a,b):
    (l,k),(r,t)=[effect76(x,y) for x,y in zip(a,b)]
    out=[*(l+r),*abs(l-r)]
    for x,y in zip(k,t):
        common=len(x&y)
        out.extend([log1p(common),common/max(1,min(len(x),len(y))),common/max(1,len(x|y))])
    return out
def work76(job):
    n,items=job
    raw=batch(ROOT/sha(n.encode())[:16],sorted({v for i,snaps in items for s in snaps for v in s}))
    cache={}
    out=[]
    for i,snaps in items:
        values=[]
        for j,k in edges:
            # Order by contents, never by revision age.
            a,b=sorted((tuple(snaps[j]),tuple(snaps[k])),key=lambda row:tuple(raw[v] for v in row))
            if (a,b) not in cache:cache[a,b]=feature76([raw[v] for v in a],[raw[v] for v in b])
            values.append(cache[a,b])
        out.append((i,values))
    return out
def generate56(jobs,pool,t):
    path=R/f'episodes76_{t}.npz'
    if path.exists():return
    out=sorted(v for a in pool.map(work76,jobs) for v in a)
    assert all(i==j for i,(j,f) in enumerate(out))
    x=np.asarray([v for _,v in out],np.float16)
    assert x.shape==(len(out),10,64)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x);tmp.replace(path)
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
        for t in (*VALID,*TRAIN):
            jobs=defaultdict(list)
            for i,r in enumerate(rows36(t)):
                k=r['ids'].index(candidate(r))
                ordered=[-1,k]+[j for j in range(4) if j!=k]
                jobs[r['repo']].append((i,[r['blobs'][2*j+2:2*j+4] for j in ordered]))
            generate56(jobs.items(),pool,t)
        training(pool)


