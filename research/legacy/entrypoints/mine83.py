from broker22 import inventory17,spine,sha,Path,batch,structural,combinations,load
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json,warnings
ROOT=Path('../../work/git12')
R=Path('results')
def init52(blocked):
    global BLOCK
    BLOCK=blocked
    warnings.simplefilter('ignore')
def mine52(job):
    n,pin,seen=job
    p,g,ed,cost=inventory17(ROOT,n,pin)
    pool=[]
    for q in sorted(ed,key=lambda v:sha(v.encode())):
        if len(g.get(q,()))!=1:continue
        paths=sorted((f for f,v in ed[q].items() if v[2]),key=lambda f:sha((q+f).encode()))[:5]
        count=0
        for pair in combinations(paths,2):
            if (q,pair) in seen:continue
            state=tuple(ed[q][v][1] for v in pair)
            hist=[state];ids=[q]
            for h in spine(g,q):
                if h not in ed or not g[h]:break
                if not any(k in ed[h] for k in pair):continue
                delta=[ed[h].get(k,(v,v,True)) for k,v in zip(pair,state)]
                if any(not ok or b!=v for (_,b,ok),v in zip(delta,state)):break
                state=tuple(a for a,_,_ in delta)
                if state==hist[-1]:continue
                if state in hist or not BLOCK.isdisjoint(state):break
                hist.append(state);ids.append(g[h][0])
                if len(hist)==8:break
            if len(hist)>=6 and BLOCK.isdisjoint(hist[0]):
                pool.append((pair,hist,ids))
                count+=1
                if count==2:break
        if len(pool)>=140:break
    blobs=batch(p,sorted({v for _,hist,_ in pool for pair in hist for v in pair}))
    @lru_cache(None)
    def syntax(b):
        try:return sha(structural(blobs[b]).encode())
        except (SyntaxError,ValueError,RecursionError):return None
    out=[]
    for pair,hist,ids in pool:
        if not all(h in blobs for s in hist for h in s):continue
        if not all(syntax(h) for s in hist[:3] for h in s):continue
        if any(syntax(x)==syntax(y) for x,y in zip(hist[0],hist[1])):continue
        if any(not ({t.strip() for t in blobs[x].splitlines() if len(t.strip())>=10}&{t.strip() for t in blobs[y].splitlines()}) for x,y in zip(hist[0],hist[1])):continue
        out.append((pair,hist,ids))
    return n,out
if __name__=='__main__':
    from dev40 import learn33,rows36,VALID
    learn33.init()
    blocked=set();owners=set()
    for t in (*VALID,4,7):
        for r in rows36(t):
            blocked.update(r['blobs']);owners.add(r['repo'].split('/')[0].lower())
    names={json.loads(s)[0] for s in open(R/'clean44.jsonl')}
    for f in sorted(Path('.').glob('pins*.json')):
        if int(f.stem[4:6])<36:names.update(load(f))
    known={n:{(ids[0],tuple(p)) for p,h,ids in cases} for n,cases in map(json.loads,open(R/'large52.jsonl'))}
    tasks=[]
    for n in sorted(names):
        if n.split('/')[0].lower() in owners:continue
        f=ROOT/sha(n.encode())[:16]/'pinned'
        if f.exists():tasks.append((n,f.read_text().strip(),known[n]))
    dest=R/'extra83.jsonl'
    existing=[json.loads(s) for s in open(dest)] if dest.exists() else []
    assert [n for n,_ in existing]==[n for n,p,_ in tasks[:len(existing)]]
    count=sum(len(v) for n,v in existing)
    size=len(tasks)
    print(size,count,flush=True)
    with open(dest,'a') as out,ProcessPoolExecutor(6,initializer=init52,initargs=(blocked,)) as pool:
        for i,(n,data) in enumerate(pool.map(mine52,tasks[len(existing):]),start=len(existing)):
            print(json.dumps([n,data]),file=out,flush=True)
            count+=len(data)
            if i%300==0:print(i,count,flush=True)
    print(size,count,flush=True)

