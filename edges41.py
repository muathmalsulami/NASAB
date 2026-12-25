from dev40 import *
from nasab.scale31 import distance
from nasab.fragment30 import patch,digest

@lru_cache(16384)
def code_edge(a,b):
    if a>b:return code_edge(b,a)
    diff=distance(a,b)
    changes=patch(a,b)
    return [*diff,len(a)+len(b),diff[2]/(len(a)+len(b)+1),max((h[-1] for h in changes),default=0),a!=b],digest(changes)

def pair_metrics(a,b):
    (m,r),(n,s)=[code_edge(l,t) for l,t in zip(a,b)]
    shares=[]
    for l,t in zip(r,s):
        common=len(l&t)
        shares.extend([common,common/(1+len(l|t)),len(l^t)])
    return [*m,*n,*shares]

def compute(job):
    repo,data=job
    b=batch(ROOT/sha(repo.encode())[:16],sorted({k for i,keys,dig in data for k in keys}))
    out=[]
    for i,keys,dig in data:
        raw=[b[k] for k in keys]
        assert list(map(sha,raw))==dig
        snaps=[raw[j:j+2] for j in range(0,10,2)]
        out.append((i,[pair_metrics(snaps[u],snaps[v]) for u,v in EDGES]))
    return out

def pairdata(rows):
    jobs=defaultdict(list)
    for i,t in enumerate(rows):
        k=t['ids'].index(candidate(t))
        idx=[0,1]+[j*2+2+v for j in [k]+[z for z in range(4) if z!=k] for v in range(2)]
        jobs[t['repo']].append((i,[t['blobs'][j] for j in idx],[t['digests'][j] for j in idx]))
    with ThreadPoolExecutor(6) as pool:
        return np.log1p(np.stack([v for _,v in sorted(item for part in pool.map(compute,jobs.items()) for item in part)]))

def edge_target(rows):
    out=[]
    for t in rows:
        k=candidate(t)
        ages=[0]+[1+t['ordered'].index(v) for v in [k]+[h for h in t['ids'] if h!=k]]
        out.append([abs(ages[a]-ages[b]) for a,b in EDGES])
    return np.array(out)
def exposed(rows,t,rate,x,cost):
    with np.load(R/f'clock37_{t}.npz') as f:
        assert list(f['digest'])==[sha(str(r['digests']).encode()) for r in rows]
        data=f['x']
    with np.load(R/f'exposure{t}.npz') as z:cols=z['data']
    a=np.zeros((len(rows),160));left=int(rate*UNIT*sum(len(r['context']) for r in rows))
    actual=np.zeros_like(cost)
    for i in np.argsort(-x[:,0],kind='stable'):
        remaining=MAX-rows[i]['listing']-rows[i]['base']
        for j in range(len(dirs(rows[i])[0])):
            col=cols[i,j]
            paid=bool(col[0])
            if min(left,remaining)<(2-paid)*(2048+8192):continue
            q,b=map(int,col[1:3])
            price=2048+min(q,8192)+(not paid)*(2048+min(b,8192))
            actual[i]+=price;left-=price;remaining-=price
            if q>8192 or (not paid and b>8192):continue
            if not paid:
                if min(left,remaining)<3*10240:continue
                price=int(6144+np.minimum(8192,col[3:6]).sum())
                actual[i]+=price;left-=price;remaining-=price
                if max(col[3:6])>8192:continue
            a[i]+=data[i,j]
    np.testing.assert_array_equal(actual,cost)
    return a

def save41(tag):
    r=rows36(tag)
    x,y,d=fold37(tag)
    _,cost=acquire(r,tag,.12,x[:,0])
    trees=exposed(r,tag,.12,x,cost)
    raw=pairdata(r)
    labels=edge_target(r) if tag in TRAIN else np.full((len(r),10),-1)
    np.savez_compressed(R/f'graphs41_{tag}.npz',x=x,y=y,d=d,trees=trees,raw=raw,aux=labels,spent=cost,verify=[sha(str(t['digests']).encode()) for t in r])
    print(tag,len(r),flush=True)

if __name__=='__main__':
    learn33.init()
    for t in (*TRAIN,*VALID,4,7):save41(t)
