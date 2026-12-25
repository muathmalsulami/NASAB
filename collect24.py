from context22 import catalog,git,sha1blob,PurePosixPath
from fetch09 import load,save,Path,sha,sys,cf
import subprocess,io
from collections import defaultdict
R=Path('results')
def path(v):
    return R/({'23':'steps23','r':'replication23','24':'steps24'}.get(v,'steps'+v+'_22')+'.json')
def select(panels,paths):
    fs=set.intersection(*(set(c) for c in panels))-set(paths)
    def meta(f):
        ids=[c[f][0] for c in panels]
        return -len(set(ids)),sum(c[f][1] for c in panels),sha(f.encode())
    ordered=sorted(fs,key=meta)
    active=[f for f in ordered if meta(f)[0]<-1]
    quiet=[f for f in ordered if meta(f)[0]==-1]
    return active[:12]+quiet[:8],len(active),len(quiet)
def one(job):
    root,n,rows=job
    p=root/sha(n.encode())[:16]
    cache={};out={};requests={}
    for i,r in rows:
        dirs=sorted({str(PurePosixPath(f).parent) if '/' in f else '' for f in r['paths']})
        tables=[];cost=0
        for k in r['ids']:
            cc={}
            for d in dirs:
                if (k,d) not in cache:cache[k,d]=catalog(p,k,[d])
                files,b=cache[k,d];cc.update(files);cost+=b+2048
            tables.append(cc)
        assert cost==r['listing']
        fs,a,b=select(tables,r['paths'])
        rec=dict(active=a,stable=b,items=[],check=sha(str(r['digests']).encode()))
        out[i]=rec
        for f in fs:
            if '\n' in f or '\r' in f:raise ValueError('path')
            ids=[c[f][0] for c in tables]
            item=dict(groups=[ids.index(h) for h in ids],sizes=[c[f][1] for c in tables])
            rec['items'].append(item)
            requests.setdefault(r['commit']+':'+f,[]).append((ids,item))
    if not requests:return out
    raw=subprocess.run(['git','-C',str(p),'cat-file','--batch-check'],input=('\n'.join(requests)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout
    targets=[];blobs=set()
    for line in raw.decode().splitlines():
        if line.endswith(' missing'):targets.append((None,0));continue
        h,k,b=line.split();size=int(b)
        h=h if k=='blob' and 512<=size<=32768 else None
        if h:blobs.add(h)
        targets.append((h,min(32768,size)))
    if blobs:
        stream=io.BytesIO(subprocess.run(['git','-C',str(p),'cat-file','--batch'],input=('\n'.join(sorted(blobs))+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout)
        for h in sorted(blobs):
            key,k,b=stream.readline().decode().split()
            assert h==key==sha1blob(stream.read(int(b))) and stream.read(1)==b'\n'
    for pairs,(h,b) in zip(requests.values(),targets,strict=True):
        for ids,item in pairs:
            item.update(price=2048+b,match=ids.index(h) if h in ids else -1 if h else -2)
    return out
if __name__=='__main__':
    for v in sys.argv[2:]:
        rows=load(path(v));jobs=defaultdict(list)
        for i,r in enumerate(rows):jobs[r['repo']].append((i,r))
        with cf.ThreadPoolExecutor(8) as pool:
            out={i:rec for part in pool.map(one,[(Path(sys.argv[1]),k,g) for k,g in jobs.items()]) for i,rec in part.items()}
        save(R/f'catalog{v}_24.json',[out[i] for i in range(len(rows))])
        print(v,len(out),sum(len(t['items']) for t in out.values()),flush=True)
