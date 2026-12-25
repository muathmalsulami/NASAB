from exposure33 import *
from broker22 import git,spine
from itertools import islice

def older(repo):
    p=ROOT/sha(repo.encode())[:16]
    h=(p/'pinned').read_text().strip()
    dag=git(p,'rev-list','--parents',h)
    graph={v:x for v,*x in (line.split() for line in dag.decode().splitlines())}
    raw=git(p,'log','--topo-order','--diff-merges=first-parent','--format=commit %H %P',
            '--no-renames','--raw','--no-abbrev','-500',h)
    records={}
    for line in raw.splitlines():
        if line.startswith(b'commit '):
            ids=line.split()[1:]
            files=set()
            records[ids[0].decode()]=files
        elif line.startswith(b':') and len(ids)>1:files.add(line.partition(b'\t')[2])
    return graph,records,len(raw)+len(dag)

def summary(paths,events,delta):
    one,two=paths
    keys=set(paths)
    within={b''}
    for p in paths:
        while b'/' in p:
            p=p.rpartition(b'/')[0]
            within.add(p)
    def visible(p):
        while p.rpartition(b'/')[0] not in within:p=p.rpartition(b'/')[0]
        return p
    rows=[({visible(p) for p in fs-keys},len(fs&keys)) for fs in events]
    n=len(rows)
    result=[]
    for bucket in (rows,[t for t in rows if t[1]],[t for t in rows if t[1]==2],[t for t in rows if not t[1]]):
        sizes=[len(f) for f,_ in bucket]
        overlap=[len(f&delta) for f,_ in bucket]
        sub=[a/(1+b+len(delta)-a) for a,b in zip(overlap,sizes)]
        result.extend([np.log1p(len(bucket)),np.log1p(sum(sizes)/(1+len(bucket))),
                       sum(a>=len(delta) for a in sizes)/(1+len(bucket)),max(sub,default=0),
                       sum(sub)/(1+len(bucket)),max(overlap,default=0)/(1+len(delta))])
    out=[]
    for f in delta:
        near=[(s,k) for s,k in rows if f in s]
        m=len(near)
        co=sum(k>0 for s,k in near)
        alone=sum(len(s)==1 and not k for s,k in near)
        out.append([np.log1p(m),np.log1p(m-co),np.log1p(co),co/(1+m),alone/(1+m),
                    sum(len(s&delta)==1 for s,k in near)/(1+m),m>0 and co==0])
    a=np.asarray(out or [[0]*7],float)
    return np.r_[result,a.max(0),a.mean(0),a.min(0),np.log1p(a.sum(0)),n>0]

def work(job):
    repo,group=job
    graph,records,cost=older(repo)
    keys=sorted({rev+':'+d for i,r,k in group for d in dirs(r)[0] for rev in (r['commit'],k)})
    assert all('\n' not in t and '\r' not in t for t in keys)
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
        cache[key]=table
    out=[]
    for i,r,k in group:
        assert cost==r['log_bytes'],(repo,cost,r['log_bytes'])
        events=[]
        for rev in islice(spine(graph,r['ordered'][-1]),1,156):
            if rev not in records:break
            events.append(records[rev])
        assert abs(np.log1p(len(events))-r['past'][0])<1e-6
        delta=set()
        for d in dirs(r)[0]:
            q=cache[r['commit']+':'+d];c=cache[k+':'+d]
            omit={p[len(d)+bool(d):].split('/')[0].encode() for p in r['paths'] if not d or p.startswith(d+'/')}
            delta.update(((d+'/').encode() if d else b'')+f for f in (q.keys()|c.keys())-omit if q.get(f)!=c.get(f))
        out.append((i,summary([p.encode() for p in r['paths']],events,delta)))
    return out

def prep(rows,tag):
    jobs=defaultdict(list)
    for i,r in enumerate(rows):jobs[r['repo']].append((i,r,candidate(r)))
    with ThreadPoolExecutor(7) as pool:
        data=sorted(v for group in pool.map(work,jobs.items()) for v in group)
    np.savez_compressed(R/f'history35_{tag}.npz',x=np.stack([v for i,v in data]),digest=[sha(str(r['digests']).encode()) for r in rows])
if __name__=='__main__':
    for i,r in [*enumerate(known()+[testrows()]),*((t,hold30(t)) for t in ('32','32b','33'))]:
        prep(r,i);print(i,len(r),flush=True)
