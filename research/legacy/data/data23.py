from data22 import *
from broker17 import git
from concurrent.futures import ThreadPoolExecutor
import subprocess

def catalogs(root,rows,v):
    groups={}
    for r in rows:groups.setdefault(r['repo'],[]).append(r)
    def one(name):
        p=root/sha(name.encode())[:16]
        keys=sorted({h for r in groups[name] for t in r['context'] for h in t['oids']})
        if not keys:return {}
        out=subprocess.run(['git','-C',str(p),'cat-file','--batch-check=%(objectsize)'],
            input=('\n'.join(keys)+'\n').encode(),stdout=subprocess.PIPE,check=True)
        return dict(zip(keys,map(int,out.stdout.splitlines()),strict=True))
    sizes={}
    with ThreadPoolExecutor(6) as pool:
        for g in pool.map(one,groups):sizes.update(g)
    for r in rows:
        for t in r['context']:
            n=t['bytes']-5*2048-sum(sizes[h] for h in t['oids'])
            assert 0<=n<=32768
    save(R/f'sizes{v}_23.json',sizes)
def fresh(root):
    seen=set();names=set()
    for n in [f'steps{v}_22' for v in range(18,23)]+['prior17']+[f'fresh{i}' for i in range(17,22)]:
        for r in load(R/(n+'.json')):
            seen.update(r['digests']);names.add(owner(r))
    data=[];audit=[]
    for n in sorted(load('pins23.json')|load('extra23.json')):
        rows=load(root/sha(n.encode())[:16]/'steps23.json')
        why='eligible'
        if not rows:why='no quartet'
        elif owner(rows[0]) in names:why='owner'
        elif any(seen.intersection(r['digests']) for r in rows):why='overlap'
        else:
            data.extend(rows)
            names.add(owner(rows[0]))
            for r in rows:seen.update(r['digests'])
        audit.append(dict(repo=n,n=len(rows),status=why))
    save(R/'inventory23.json',audit)
    save(R/'steps23.json',data)
    catalogs(root,data,23)
    print(len(data),len(set(map(owner,data))))
def source(v):
    rows=load(R/('steps23.json' if v==23 else f'steps{v}_22.json'))
    sizes=load(R/f'sizes{v}_23.json')
    for r in rows:
        for t in r['context']:t['sizes']=[sizes[h] for h in t['oids']]
    return sorted(rows,key=lambda r:sha(str(r['digests']).encode()))
def partition(rows):
    ns=sorted(set(map(owner,rows)),key=lambda n:sha(('cal23/'+n).encode()))
    reserve=set(ns[::4])
    return [[r for r in rows if (owner(r) in reserve)==b] for b in (True,False)]
if __name__=='__main__':
    root=Path(sys.argv[1])
    if '--fresh' in sys.argv:fresh(root)
    else:
        for v in (21,22):catalogs(root,load(R/f'steps{v}_22.json'),v)

