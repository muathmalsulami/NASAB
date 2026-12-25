from relate36 import *
LIMIT36=24576
RESERVE36=2*(2048+LIMIT36)

@lru_cache(4096)
def signature(a,b):
    l=a.splitlines();r=b.splitlines()
    diff=[set(),set(),set(),set()]
    regions=0;last=-1
    ops=Levenshtein.editops(l,r)
    for op in ops:
        if last<0 or op.src_pos-last>3:regions+=1
        last=op.src_pos
        u=l[last] if op.tag!='insert' else b''
        v=r[op.dest_pos] if op.tag!='delete' else b''
        diff[0].add((u,v))
        left=set(re.findall(rb'\w{2,}',u));right=set(re.findall(rb'\w{2,}',v))
        diff[1].update((w,False) for w in left-right)
        diff[1].update((w,True) for w in right-left)
        diff[2].update(words(u+b' '+v))
        diff[3].add((op.tag,bool(left-right),bool(right-left)))
    return diff,len(ops),regions

def similarity36(data,side):
    sig=[signature(x,y) for x,y in zip(data[2:],data[:2])]
    s,n,h=signature(*side)
    v=[log1p(n),log1p(h),log1p(sum(map(len,side))),log1p(n)-log1p(sum(g[1] for g in sig))]
    for i,items in enumerate(s):
        a,b=[g[0][i] for g in sig]
        common=items&(a|b)
        v.extend([log1p(len(common)),log1p(len(items-common)),log1p(len(items&a&b)),len(common)/(1+len(items)),len(common)/(1+len(a|b)),min(len(items&a),len(items&b))/(1+len(items))])
    return v

def read36(p,keys):
    buf=io.BytesIO(subprocess.run(['git','-C',str(p),'cat-file','--batch'],input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout)
    out={}
    for key in keys:
        oid,kind,n=buf.readline().split()
        assert oid.decode()==key and kind==b'blob' and int(n)<=65536
        out[key]=buf.read(int(n))
        assert buf.read(1)==b'\n'
    return out

def select36(p,group,cache):
    pending=[]
    for i,r,k,bl in group:
        items=[]
        for d in dirs(r)[0]:
            q=cache[r['commit']+':'+d];c=cache[k+':'+d]
            omit={f[len(d)+bool(d):].split('/')[0].encode() for f in r['paths'] if not d or f.startswith(d+'/')}
            for f in (q.keys()&c.keys())-omit:
                if q[f]==c[f] or not all(t[f][0].startswith(b'100') for t in [q,c]):continue
                if not f.lower().endswith((b'.py',b'.txt',b'.toml',b'.md',b'.rst',b'.yaml',b'.yml',b'.cfg',b'.js',b'.ini')):continue
                items.append((int(not f.endswith(b'.py')),sha(d.encode()+b'/'+f),c[f][1].hex(),q[f][1].hex()))
        if items:pending.append((i,bl,min(items)[2:]))
    out={i:np.zeros(30) for i,_,_,_ in group}
    if not pending:return list(out.items())
    keys=sorted({k for i,bl,side in pending for k in side})
    sizes=dict(zip(keys,map(int,subprocess.run(['git','-C',str(p),'cat-file','--batch-check=%(objectsize)'],
        input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout.splitlines()),strict=True))
    raw=read36(p,sorted({b for i,bl,side in pending if max(sizes[h] for h in side)<=LIMIT36 for b in [*bl,*side]})) if any(max(sizes[h] for h in side)<=LIMIT36 for i,bl,side in pending) else {}
    for i,bl,side in pending:
        cost=sum(2048+min(sizes[h],LIMIT36) for h in side)
        out[i][0]=cost
        if max(sizes[h] for h in side)<=LIMIT36:
            out[i][1]=1
            out[i][2:]=similarity36([raw[h] for h in bl],[raw[h] for h in side])
    return list(out.items())

def worker(job):
    repo,group=job
    p=ROOT/sha(repo.encode())[:16]
    keys=sorted({rev+':'+d for i,r,k,bl in group for d in dirs(r)[0] for rev in (r['commit'],k)})
    assert all('\n' not in k and '\r' not in k for k in keys)
    buf=io.BytesIO(subprocess.run(['git','-C',str(p),'cat-file','--batch'],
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
        cache[key]=table
    return select36(p,group,cache)
def save36(t,r):
    jobs=defaultdict(list)
    for i,row in enumerate(r):
        k=candidate(row);j=row['ids'].index(k)
        jobs[row['repo']].append((i,row,k,row['blobs'][:2]+row['blobs'][2+2*j:4+2*j]))
    with ThreadPoolExecutor(6) as pool:
        data=sorted(v for a in pool.map(worker,jobs.items()) for v in a)
    np.savez_compressed(R/f'support36_{t}.npz',x=np.stack([v for i,v in data]),digest=[sha(str(a['digests']).encode()) for a in r])
    print(t,flush=True)
if __name__=='__main__':
    learn33.init()
    for t in (*FOLDS,*TESTDEV,*EXTRA,4,7,"36","36b"):save36(t,rows36(t))
