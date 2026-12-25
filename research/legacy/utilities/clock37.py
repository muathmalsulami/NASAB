from rank36 import *
from itertools import combinations,permutations
EDGES=list(combinations(range(5),2))
ORDERS=[(0,1,*p) for p in permutations((2,3,4))]
PATHS=np.array([[EDGES.index(tuple(sorted(e))) for e in zip(p,p[1:])] for p in ORDERS])

def per_dir(tables,omit):
    types=np.zeros((10,6))
    masks=[]
    for f in set().union(*tables)-omit:
        h=[t.get(f) for t in tables]
        if len(set(h))==1:continue
        flag=np.array([h[u]!=h[v] for u,v in EDGES])
        masks.append(flag)
        types[:,0]+=flag
        s=f.lower()
        cat=1 if next(v for v in h if v)[0]==b'40000' else 2 if s.endswith(b'.py') else 3 if s.endswith((b'.md',b'.rst',b'.txt')) else 4
        types[:,cat]+=flag
        if None in h:types[:,5]+=flag
    m=np.array(masks,float).reshape(-1,10)
    return np.r_[types.ravel(),(m.T@m).ravel()]

def fetch(job):
    repo,group=job
    keys=sorted({rev+':'+d for i,r,k in group for d in dirs(r)[0] for rev in ([r['commit'],*r['ids']] )})
    assert all('\n' not in k and '\r' not in k for k in keys)
    buf=io.BytesIO(subprocess.run(['git','-C',str(ROOT/sha(repo.encode())[:16]),'cat-file','--batch'],
        input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout)
    cache={}
    for key in keys:
        h,kind,n=buf.readline().split()
        assert kind==b'tree' and len(h)==40
        raw=buf.read(int(n));assert buf.read(1)==b'\n'
        table={};pos=0
        while pos<len(raw):
            l=raw.index(b'\0',pos)
            mode,name=raw[pos:l].split(b' ',1)
            table[name]=(mode,raw[l+1:l+21])
            pos=l+21
        cache[key]=(len(raw),table)
    out=[]
    for i,r,k in group:
        ds,parents=dirs(r);items=[]
        for d in ds:
            qa,q=cache[r['commit']+':'+d];ca,c=cache[k+':'+d]
            paid=d in parents
            omit={p[len(d)+bool(d):].split('/')[0].encode() for p in r['paths'] if not d or p.startswith(d+'/')}
            revs=[r['commit'],k]+[v for v in r['ids'] if v!=k]
            items.append(per_dir([cache[v+':'+d][1] for v in revs],omit))
        out.append((i,items))
    return out

def prepare37(rows,t):
    jobs=defaultdict(list)
    for i,r in enumerate(rows):jobs[r['repo']].append((i,r,candidate(r)))
    with ThreadPoolExecutor(6) as pool:
        data=sorted(v for a in pool.map(fetch,jobs.items()) for v in a)
    a=np.zeros((len(rows),max(len(g) for _,g in data),160),dtype=np.int32)
    for i,g in data:a[i,:len(g)]=g
    np.savez_compressed(R/f'clock37_{t}.npz',x=a,digest=[sha(str(r['digests']).encode()) for r in rows])
    print(t,len(rows),flush=True)

def derive(a,dist):
    types=a[:,:60].reshape(-1,10,6)
    gram=a[:,60:].reshape(-1,10,10)
    code=np.log1p(dist)
    ext=np.log1p(types[:,:,0])
    # Marginalize over the six possible orders of the other snapshots.
    cost=(ext+code.sum(2))[:,PATHS].sum(2)
    weights=softmax(-2*(cost-cost.min(1,keepdims=True)),axis=1)
    result=[]
    for path in PATHS:
        edges=path[1:]
        hist=types[:,edges,:]
        now=types[:,0,:]
        mu=hist.mean(1)
        v=np.log1p(now)-np.log1p(mu)
        ll=np.log((3+2)/(3+1))*(hist.sum(1)+.5+now)-np.log(2)*now
        overlaps=gram[:,0,edges]
        common=overlaps/(1+hist[:,:,0]+now[:,0,None]-overlaps)
        prev=gram[:,edges[:-1],edges[1:]]
        other=prev/(1+hist[:,:-1,0]+hist[:,1:,0]-prev)
        both=(dist[:,edges,:]>0).all(2)
        width=hist[:,:,0]
        own=now[:,0]
        expected=((width*both).sum(1)+mu[:,0])/(both.sum(1)+1)
        residual=own[:,None]-overlaps
        code_share=code[:,edges].sum(2)
        affinity=code_share/(1+code_share+np.log1p(width))
        baseline=code[:,0].sum(1)
        current=baseline/(1+baseline+ext[:,0])
        cov=np.mean((affinity-affinity.mean(1,keepdims=True))*(width-mu[:,0,None]),axis=1)
        result.append(np.c_[v,ll,common[:,0],common.mean(1),common.max(1),other.mean(1),
            common.mean(1)-other.mean(1),both.sum(1),both[:,0],np.log1p(expected)-ext[:,0],
            np.log1p(residual.min(1)),np.log1p(residual.mean(1)),current-affinity.mean(1),
            current-affinity[:,0],np.arcsinh(cov),np.log1p(overlaps.sum(1)),
            np.log1p(width[:,0])-ext[:,0],np.log1p(width.max(1))-ext[:,0],
            np.log1p((width*~both).sum(1)),np.log1p((overlaps*~both).sum(1))])
    return np.c_[np.einsum('ij,jik->ik',weights,np.array(result)),weights.max(1)]

def clock(rows,t,rate,x,cost):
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
    dist=[]
    for r in rows:
        k=r['ids'].index(candidate(r))+1
        ix=[0,k]+[j for j in range(1,5) if j!=k]
        g=r['distances']
        dist.append([g[ix[u]][ix[v]] for u,v in EDGES])
    return derive(a,np.array(dist))

if __name__=='__main__':
    learn33.init()
    for t in (*TRAIN,'36','36b','36c',4,7,*TESTDEV,*DEV):prepare37(rows36(t),t)
