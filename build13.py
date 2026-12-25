"""Natural simultaneous two-path modifications verified from bare Git objects."""
from cases12 import *
from audit12 import structural
from nasab.risk12 import extract
from itertools import combinations
from functools import lru_cache
import warnings
R=Path('results')

def eligible(path):
    s=path.lower().split('/')
    return (re.fullmatch(r'[a-zA-Z0-9_./-]+\.py',path) and not any(
        x in ('tests','test','testing','examples','docs','benchmarks','vendor','_vendor','migrations','fixtures','generated') for x in s)
        and s[-1] not in ('setup.py','__init__.py','__about__.py','conftest.py')
        and not s[-1].startswith('test_') and 'version' not in s[-1])

def history(data):
    out=[]
    for line in data.decode('utf8','replace').splitlines():
        if line.startswith('commit '):
            ids=line.split()[1:]
            changes={}
            out.append((ids,changes))
        elif line.startswith(':') and len(ids)>1:
            desc,_,path=line.partition('\t')
            if eligible(path):
                before,after,old,new,op=desc.split()
                changes[path]=(old,new,op=='M' and before.startswith(':100') and after.startswith('100'))
    return out

def proposals(hist):
    for j,(ids,files) in enumerate(hist):
        if len(ids)!=2:continue
        cand=sorted((f for f,v in files.items() if v[-1]),key=lambda f:sha((ids[0]+f).encode()))[:5]
        for paths in combinations(cand,2):
            query=tuple(files[f][1] for f in paths)
            state=query
            refs=[]
            for parents,edits in hist[j:]:
                if len(parents)<2:break
                changes=[edits.get(f,(b,b,True)) for f,b in zip(paths,state)]
                if any(not valid or b!=v for (_,b,valid),v in zip(changes,state)):break
                state=tuple(a for a,b,flag in changes)
                if state!=query and not any(v==state for _,v in refs):
                    refs.append((parents[1],state))
                if len(refs)==5:break
            if len(refs)==5 and refs[0][0]==ids[1]:
                yield (ids[0],paths,query,refs)

def checked(p,rows):
    checks=[]
    for commit,paths,q,refs in rows:
        checks.append((commit+'^',refs[0][0]))
        for rev,ids in [(commit,q)]+refs:
            checks.extend((rev+':'+f,b) for f,b in zip(paths,ids))
    if checks:
        out=subprocess.run(['git','-C',str(p),'cat-file','--batch-check=%(objectname)'],
            input=('\n'.join(k for k,v in checks)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout
        if out.decode().splitlines()!=[v for k,v in checks]:raise ValueError(p)

def run(job):
    base,n,head=job
    p,data=inventory(base,n,head)
    cand=sorted(proposals(history(data)),key=lambda r:sha(str(r[:2]).encode()))[:90]
    ids={b for _,_,q,refs in cand for row in [q]+[v for k,v in refs] for b in row}
    blobs=batch(p,sorted(ids))
    @lru_cache(None)
    def syntax(b):
        try:return sha(structural(blobs[b]).encode())
        except (SyntaxError,ValueError,RecursionError):return None
    chosen=[]
    for record in cand:
        commit,paths,q,refs=record
        if any(row[0]==commit for row in chosen):continue
        if any(h not in blobs for row in [q]+[v for k,v in refs] for h in row):continue
        if any(not syntax(x) or not syntax(y) or syntax(x)==syntax(y) for x,y in zip(q,refs[0][1])):continue
        if any(not ({s.strip() for s in blobs[x].splitlines() if len(s.strip())>=10}&
                    {s.strip() for s in blobs[y].splitlines()}) for x,y in zip(q,refs[0][1])):continue
        if len(data)+11*2048+sum(len(blobs[b]) for row in [q]+[v for k,v in refs] for b in row)>2097152:continue
        chosen.append(record)
        if len(chosen)==16:break
    if len(chosen)<3:return n,[]
    checked(p,chosen)
    rows=[]
    for commit,paths,q,refs in chosen:
        for missing in (0,1):
            available=refs[missing:missing+4]
            keys,pairs,graphs=encode([blobs[h] for h in q],{k:[blobs[h] for h in v] for k,v in available})
            used=[*q,*[b for k in keys for b in dict(available)[k]]]
            rows.append(dict(repo=n,commit=commit,paths=paths,truth=None if missing else refs[0][0],parent=refs[0][0],
                ids=keys,pairs=pairs,graphs=graphs,blobs=used,digests=[sha(blobs[b]) for b in used],
                lengths=[len(blobs[b]) for b in used],log_bytes=len(data)))
    return n,rows

def encode(query,refs):
    from nasab.risk12 import profile,pair,Indel
    if len(query)!=2 or len(refs)!=4 or any(len(row)!=2 for row in refs.values()) or len(set(map(tuple,refs.values())))!=4:
        raise ValueError('two paths and four distinct snapshots required')
    ids=sorted(refs,key=lambda k:tuple(sha(b) for b in refs[k]))
    pairs=[]
    graphs=[]
    for j,b in enumerate(query):
        z=profile(b)
        pp=[profile(refs[i][j]) for i in ids]
        pairs.append([pair(z,r) for r in pp])
        graphs.append([[Indel.normalized_distance(a[0],c[0]) for c in pp] for a in pp])
    return ids,pairs,graphs

if __name__=='__main__':
    warnings.simplefilter('ignore')
    root=Path(sys.argv[1])
    hold='--hold' in sys.argv
    pins=load('pins13.json') if hold else {**load('pins12.json'),**{n:r['head'] for n,r in load(R/'more12.json').items()}}
    for n in ['nextcord/nextcord','disnakeDev/disnake']:pins.pop(n,None)
    with cf.ProcessPoolExecutor(5) as pool:
        result=dict(pool.map(run,[(root,n,v) for n,v in sorted(pins.items())]))
    rows=[v for group in result.values() for v in group]
    print(len(pins),len(set(r['repo'] for r in rows)),len(rows))
    save(R/('hold13.json' if hold else 'dev13.json'),rows)

