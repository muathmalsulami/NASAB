from outside55 import *
from support36 import read36
from style44 import describe as editsets
from trial43 import panel
from math import log1p
LIMIT61=24576
def plans61(item):
    n,rows=item
    cache={}
    p=ROOT/sha(n.encode())[:16]
    keys=[oid+':'+folder for i,paths,ids,bl,mid in rows for folder in dirs(dict(paths=paths))[0] for oid in ids]
    tables(p,keys,cache)
    plans=[]
    for i,paths,ids,bl,mid in rows:
        changed=[]
        for d in dirs(dict(paths=paths))[0]:
            omit={v[len(d)+bool(d):].split('/')[0].encode() for v in paths if not d or v.startswith(d+'/')}
            q,c,*others=[cache[oid+':'+d][1] for oid in ids]
            for name in (q.keys()|c.keys())-omit:
                a,b=q.get(name),c.get(name)
                if a==b:continue
                if not all(v is None or v[0].startswith(b'100') for v in (a,b)):continue
                s=name.lower()
                if not s.endswith((b'.py',b'.md',b'.rst',b'.txt',b'.toml',b'.yaml',b'.yml',b'.ini',b'.cfg',b'.js')):continue
                path=(d.encode()+b'/' if d else b'')+name
                h=[t.get(name) for t in others]
                label=-1
                if mid:
                    parent=cache[mid+':'+d][1].get(name)
                    label=0 if parent==b else 1 if parent==a else 2
                features=[a is None,b is None,s.endswith(b'.py'),b'test' in path.lower(),s.startswith(b'.'),s.endswith((b'.rst',b'.md')),len(set(h)),h.count(b),h.count(a)]
                code=tuple(t[1].hex() if t else '' for t in (b,a))
                changed.append(((a is None or b is None,not s.endswith(b'.py'),sha(path)),code,features,label))
        plans.append((i,bl,sorted(changed,key=lambda v:v[0])[:2]))
    keys=sorted({h for _,_,calls in plans for _,code,_,_ in calls for h in code if h})
    sizes={}
    if keys:
        sizes=dict(zip(keys,map(int,subprocess.run(['git','-C',str(p),'cat-file','--batch-check=%(objectsize)'],
            input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout.splitlines()),strict=True))
    keep=sorted({h for h in keys if sizes[h]<=LIMIT61}|{h for _,bl,calls in plans if calls for h in bl})
    raw=read36(p,keep) if keep else {}
    raw['']=b''
    out=[]
    for i,bl,calls in plans:
        rows=np.zeros((2,227),np.float32)
        rows[:,1]=-1
        for j,(_,code,meta,target) in enumerate(calls):
            rows[j,0]=sum(2048+min(LIMIT61,sizes[h]) for h in code if h)
            if any(sizes[h]>LIMIT61 for h in code if h):continue
            old,new=[raw[h] for h in code]
            def feat(l,r):
                vec=editsets([l,old],[r,new])
                h=vec[vec[:,0]==1,2:].astype('f')
                if not len(h):return np.zeros(110)
                return np.r_[h.mean(0),h[:,61:96:5].max(0),h[:,64:89:5].max(0)]
            a,b=[feat(raw[l],raw[r]) for l,r in zip(bl[2:],bl[:2])]
            rows[j,1]=target
            rows[j,2:]=np.r_[1.,meta,log1p(len(old)),log1p(len(new)),(a+b)*.5,abs(a[61:]-b[61:]),abs(a[:54]-b[:54])]
        out.append((i,rows))
    return out
def write61(pool,t,jobs):
    path=R/f'support61_{t}.npz'
    if path.exists():return
    data=sorted(v for a in pool.map(plans61,jobs) for v in a)
    assert all(i==j for j,(i,v) in enumerate(data))
    x=np.stack([v for _,v in data])
    if str(t).startswith('train'):assert (x[::2,:,1]<=0).all()
    else:assert (x[:,:,1]==-1).all()
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x);tmp.replace(path)
    print(t,len(x),flush=True)
def validation(pool):
    for t in VALID:
        rows=rows36(t)
        g=defaultdict(list)
        for i,r in enumerate(rows):
            k=candidate(r)
            j=r['ids'].index(k)
            g[r['repo']].append((i,r['paths'],[r['commit'],k]+[v for v in r['ids'] if v!=k],r['blobs'][:2]+r['blobs'][2+2*j:4+2*j],None))
        write61(pool,t,g.items())
def trainsets(pool):
    source=[json.loads(line) for line in open(R/'large52.jsonl')]
    for j in range(34):
        groups=[];i=0
        for n,data in source[j*150:j*150+150]:
            items=[]
            for paths,hist,ids in data:
                for offset in (1,2):
                    items.append((i,paths,[ids[0]]+ids[offset:offset+4],hist[0]+hist[offset],ids[1]))
                    i+=1
            if items:groups.append((n,items))
        write61(pool,f'train{j}',groups)
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:validation(pool);trainsets(pool)

