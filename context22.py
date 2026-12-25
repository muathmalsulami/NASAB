"""Paid discovery and retrieval in the two changed modules' reference directories."""
from cases12 import *
from rapidfuzz.distance import Indel
from build13 import eligible
from collections import defaultdict
from pathlib import PurePosixPath
from itertools import combinations
R=Path('results')

def catalog(p,rev,dirs):
    result={}
    size=0
    for folder in dirs:
        raw=git(p,'ls-tree','-l',rev+':'+folder if folder else rev)
        size+=len(raw)
        for line in raw.decode('utf8','replace').splitlines():
            desc,_,name=line.partition('\t')
            mode,kind,h,n=desc.split()
            f=folder+'/'+name if folder else name
            if mode.startswith('100') and kind=='blob' and eligible(f) and 512<=int(n)<=32768:
                result[f]=(h,int(n))
    return result,size

def select(catalogs,exclude):
    common=set.intersection(*(set(c) for c in catalogs))-set(exclude)
    masks={}
    for f in sorted(common):
        ids=[c[f][0] for c in catalogs]
        different={j for j,(a,b) in enumerate(combinations(ids,2)) if a!=b}
        if different:masks[f]=different
    seen=set()
    chosen=[]
    while masks and len(chosen)<2:
        f=max(masks,key=lambda f:(len(masks[f]-seen),len(masks[f]),-sum(c[f][1] for c in catalogs)))
        chosen.append(f)
        seen.update(masks.pop(f))
    return chosen

def worker(job):
    base,n,rows=job
    p=base/sha(n.encode())[:16]
    cache={}
    jobs=[]
    allrefs=set()
    for r in rows:
        dirs=sorted({str(PurePosixPath(f).parent) if '/' in f else '' for f in r['paths']})
        panels=[]
        listing=0
        for k in r['ids']:
            cat={}
            for folder in dirs:
                if (k,folder) not in cache:cache[k,folder]=catalog(p,k,[folder])
                files,b=cache[k,folder]
                cat.update(files)
                listing+=b
            panels.append(cat)
        r['listing']=listing+2048*len(dirs)*4
        r['context']=[]
        for f in select(panels,r['paths']):
            ids=[c[f][0] for c in panels]
            allrefs.update(ids)
            jobs.append((r,f,ids))
    if not jobs:return rows
    txt=''.join(r['commit']+':'+f+'\n' for r,f,_ in jobs)
    checks=subprocess.run(['git','-C',str(p),'cat-file','--batch-check'],input=txt.encode(),
                    check=True,stdout=subprocess.PIPE).stdout.decode().splitlines()
    targets=[]
    for line in checks:
        if line.endswith(' missing'):targets.append(('-',0));continue
        h,kind,size=line.split()
        if kind=='blob' and 512<=int(size)<=32768:allrefs.add(h)
        targets.append((h if kind=='blob' and 512<=int(size)<=32768 else '-',min(int(size),32768)))
    import io
    b={}
    stream=io.BytesIO(subprocess.run(['git','-C',str(p),'cat-file','--batch'],
        input=('\n'.join(sorted(allrefs))+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout)
    for oid in sorted(allrefs):
        key,kind,nbytes=stream.readline().decode().split()
        b[oid]=stream.read(int(nbytes))
        if key!=oid or sha1blob(b[oid])!=oid or stream.read(1)!=b'\n':raise ValueError('content mismatch')
    for (r,f,ids),(h,size) in zip(jobs,targets,strict=True):
        if not all(v in b for v in ids):raise ValueError('non UTF8 reference')
        r['context'].append(dict(path=f,bytes=sum(len(b[v]) for v in ids)+size+5*2048,
             evidence=[Indel.normalized_distance(b[h].splitlines(),b[v].splitlines()) if h in b else -1 for v in ids],
             matches=[int(v==h and h in b) for v in ids],oids=ids))
    return rows
if __name__=='__main__':
    which='hold' if '--hold' in sys.argv else 'dev'
    d=load(R/(which+'13.json'))
    groups=defaultdict(list)
    for r in d:groups[r['repo']].append(r)
    with cf.ThreadPoolExecutor(6) as pool:
        rows=[r for g in pool.map(worker,[(Path(sys.argv[1]),n,v) for n,v in groups.items()]) for r in g]
    print(len(rows),sum(bool(r['context']) for r in rows),max(r['listing'] for r in rows))
    save(R/(which+'Context13.json'),[dict(listing=r['listing'],context=r['context'],commit=r['commit'],ids=r['ids']) for r in rows])

