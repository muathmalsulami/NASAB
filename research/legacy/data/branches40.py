from rank39 import *
from history35 import older,spine,islice
from build13 import eligible
from collections import deque
DEPTH=6
SIZE=8192
MAX_PAIR=2*(2048+SIZE)

def tables(root,keys,cache):
    keys=sorted(set(keys)-cache.keys())
    if not keys:return
    assert all('\n' not in key and '\r' not in key for key in keys)
    buf=io.BytesIO(subprocess.run(['git','-C',str(root),'cat-file','--batch'],
        input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout)
    for key in keys:
        h,kind,n=buf.readline().split()
        assert len(h)==40 and kind==b'tree'
        raw=buf.read(int(n));assert buf.read(1)==b'\n'
        table={};pos=0
        while pos<len(raw):
            l=raw.index(b'\0',pos)
            mode,name=raw[pos:l].split(b' ',1)
            table[name]=(mode,raw[l+1:l+21])
            pos=l+21
        cache[key]=(len(raw),table)

def children(d,q,c,omit,queue,files):
    for f in sorted((q.keys()|c.keys())-omit):
        a,b=q.get(f),c.get(f)
        if a==b:continue
        path=d+b'/'+f if d else f
        if a and b and a[0]==b[0]==b'40000':
            queue.append((path,a[1].hex(),b[1].hex()))
        else:
            files[path]=0 if a and b else 1 if a else -1

def stats(files,paths,events):
    dirs=Counter();kinds=Counter();roles=Counter()
    counts=np.zeros(15)
    focus={p.rsplit(b'/',1)[-1][:-3].lower() for p in paths}
    folders={p.rpartition(b'/')[0] for p in paths}
    for f,edit in files.items():
        d,_,base=f.lower().rpartition(b'/')
        dirs[d]+=1
        suffix=base.rpartition(b'.')[2]
        kinds[suffix]+=1
        typ=0 if eligible(f.decode('utf8','replace')) else 1 if b'test' in f.lower() else 2 if suffix in {b'md',b'rst',b'txt'} else 3 if suffix==b'py' else 4
        roles[typ]+=1
        counts[typ]+=1
        counts[5]+=edit==0 and typ==0
        counts[6]+=edit==1
        counts[7]+=edit==-1
        counts[8]+=d in folders
        counts[9]+=any(len(g)>=3 and g in base for g in focus)
        counts[10]+=base.startswith((b'.',b'__'))
        counts[11]+=b'version' in base or b'change' in base
        counts[12]+=suffix in (b'yml',b'yaml',b'toml',b'cfg',b'ini',b'json')
        counts[13]+=base==b'__init__.py'
        counts[14]+=1
    out=list(np.log1p(counts))
    for counter in [dirs,kinds,roles]:
        out.extend([log1p(len(counter)),log1p(max(counter.values(),default=0)),sum(v*v for v in counter.values())/(1+len(files)**2)])
    hits=Counter();previous=Counter();single=Counter()
    union=set(files)|paths
    overlap=[]
    for event in events:
        same=event & union
        if not same:continue
        hits.update(same)
        if len(same)>1:previous.update(same)
        if len(event)==1:single.update(same)
        overlap.append(len(same)/(len(union|event)))
    out.extend([max(overlap,default=0),sum(overlap)/(1+len(overlap))])
    for counter in [hits,previous,single]:
        out.extend([log1p(sum(counter[f] for f in files)),log1p(max((counter[f] for f in files),default=0)),
            sum(counter[f]>0 for f in files)/(1+len(files))])
    out.extend([log1p(sum(hits[f] and not previous[f] for f in files)),log1p(sum(not hits[f] for f in files))])
    return out

def walk(job):
    repo,group=job
    root=ROOT/sha(repo.encode())[:16]
    graph,records,cost=older(repo)
    cache={}
    tables(root,[rev+':'+d for i,r,k in group for rev in (r['commit'],k) for d in dirs(r)[0]],cache)
    cases=[]
    for i,r,k in group:
        assert cost==r['log_bytes']
        paths=set(p.encode() for p in r['paths'])
        events=[]
        for rev in islice(spine(graph,r['ordered'][-1]),1,156):
            if rev not in records:break
            events.append(records[rev])
        assert len(events)==round(np.expm1(r['past'][0]))
        queue=deque();files={}
        for d in dirs(r)[0]:
            omit={p[len(d)+bool(d):].split('/')[0].encode() for p in r['paths'] if not d or p.startswith(d+'/')}
            children(d.encode(),cache[r['commit']+':'+d][1],cache[k+':'+d][1],omit,queue,files)
        cases.append((i,paths,events,queue,files,[]))
    out=[]
    for level in range(DEPTH):
        keys=[h for i,paths,events,q,files,c in cases if q for h in q[0][1:]]
        if not keys:break
        tables(root,keys,cache)
        for i,paths,events,q,files,c in cases:
            if not q:continue
            d,a,b=q.popleft()
            na,left=cache[a];nb,right=cache[b]
            c.append(4096+min(SIZE,na)+min(SIZE,nb))
            if max(na,nb)>SIZE:
                q.clear()
                c[-1]=-c[-1]
                continue
            children(d,left,right,set(),q,files)
    for i,paths,events,q,files,c in cases:
        complete=not q and all(v>0 for v in c)
        v=stats(files,paths,events) if complete else [0.]*37
        out.append((i,c+[0]*(DEPTH-len(c)),[int(complete)]+v))
    return out
def build40(tag):
    rows=rows36(tag)
    jobs=defaultdict(list)
    for i,r in enumerate(rows):jobs[r['repo']].append((i,r,candidate(r)))
    with ThreadPoolExecutor(6) as pool:
        data=sorted(v for a in pool.map(walk,jobs.items()) for v in a)
    np.savez_compressed(R/f'branch40_{tag}.npz',x=np.stack([v for i,c,v in data]),cost=np.stack([c for i,c,v in data]),digest=[sha(str(r['digests']).encode()) for r in rows])
    print(tag,len(rows),flush=True)
if __name__=='__main__':
    learn33.init()
    for tag in (*TRAIN,*DEVELOP,'39','39b',4,7):build40(tag)
