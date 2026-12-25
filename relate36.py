from rank36 import *
IGNORE=set(b'py src test tests config main lib data doc docs init file base class self def import for and the with from none true false return'.split())
def words(s):
    return set(v.lower() for v in re.findall(rb'[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+',s) if len(v)>=3)-IGNORE
def relate(raw,paths,names):
    tokens=[words(x.encode()) for x in paths]
    for q,c in zip(raw[:2],raw[2:]):
        a,b=set(q.splitlines()),set(c.splitlines())
        tokens.append(words(b' '.join(sorted(a^b))))
    tokens.extend([words(x) for x in raw[:2]])
    changed=[words(x) for x in names]
    pool=set().union(*changed)
    v=[]
    for a,b in (tokens[:2],tokens[2:4],tokens[4:6]):
        both=a&b
        joined=a|b
        v.extend([log1p(len(both)),len(both)/(1+len(joined)),log1p(len(both&pool)),
                  log1p(len(pool&joined)),log1p(len(pool-joined)),log1p(sum(bool(t&joined) for t in changed)),
                  log1p(sum(not t&joined and bool(t) for t in changed)),len(pool&joined)/(1+len(pool))])
    v.extend(sorted(log1p(len(tokens[j]&tokens[3-j])) for j in (0,1)))
    hits=Counter(t for f in changed for t in f)
    free=[t for t in changed if t and not any(hits[w]>1 or any(w in k for k in tokens) for w in t)]
    v.extend([log1p(len(free)),len(free)/(1+len(changed)),log1p(len(pool)),log1p(sum(not f for f in changed))])
    return v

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
    source=batch(p,sorted({b for i,r,k,bl in group for b in bl}))
    out=[]
    for i,r,k,bl in group:
        names=[]
        for d in dirs(r)[0]:
            q=cache[r['commit']+':'+d];c=cache[k+':'+d]
            omit={p[len(d)+bool(d):].split('/')[0].encode() for p in r['paths'] if not d or p.startswith(d+'/')}
            names.extend(f for f in (q.keys()|c.keys())-omit if q.get(f)!=c.get(f))
        out.append((i,relate([source[b] for b in bl],r['paths'],names)))
    return out
def save36(t,r):
    jobs=defaultdict(list)
    for i,row in enumerate(r):
        k=candidate(row);j=row['ids'].index(k)
        jobs[row['repo']].append((i,row,k,row['blobs'][:2]+row['blobs'][2+2*j:4+2*j]))
    with ThreadPoolExecutor(6) as pool:
        data=sorted(v for a in pool.map(worker,jobs.items()) for v in a)
    np.savez_compressed(R/f'words36_{t}.npz',x=np.stack([v for i,v in data]),digest=[sha(str(a['digests']).encode()) for a in r])
    print(t,flush=True)
if __name__=='__main__':
    learn33.init()
    for t in (*FOLDS,*TESTDEV,*EXTRA,*DEV,4,7):save36(t,rows36(t))
