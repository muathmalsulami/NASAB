from hot56 import *
from style44 import extract,TOK,IGNORE
from math import log1p
@lru_cache(16384)
def changes(c,ref):
    delta=diff56(c,ref)
    a=lines56(c)
    words=set();indices=sorted(delta)
    for k in indices[:200]:
        t=a[k//2] if k%2 else b''
        u=b' '.join(z for z in delta[k] if z)
        words.update((set(TOK.findall(t[:500]))^set(TOK.findall(u[:500])))-IGNORE)
    return indices,delta,words
@lru_cache(8192)
def recur(c,q,history,other):
    old=[changes(c,v) for v in history]
    diff=diff56(c,q)
    out=[]
    for f,keys,ops in extract(c,q):
        pos=[2*i+(op!='insert') for op,i,j in ops[:60]]
        terms=keys[1]
        rows=[]
        for (index,delta,words),second in zip(old,other):
            distances=[nearest(v,index) for v in pos]
            overlap=[int(k in delta) for k in pos]
            identical=[k in delta and diff.get(k)==delta[k] for k in pos]
            span=[k for k in index if pos[0]-4<=k<=pos[-1]+4]
            shared=len(words&terms)
            rows.append([log1p(len(index)),log1p(len(span)),log1p(min(distances)),log1p(max(distances)),
                         sum(overlap)/len(pos),sum(identical)/len(pos),sum(v<=4 for v in distances)/len(pos),
                         log1p(shared),shared/max(1,len(terms)),log1p(len(words)),log1p(second),
                         int(bool(second) and bool(span)),int(bool(span) and not second)])
        mat=np.asarray(rows)
        states=[len({delta.get(k) for _,delta,_ in old}) for k in pos]
        out.append(np.r_[mat.min(0),mat.mean(0),mat.max(0),min(states),max(states),sum(states)/len(states)])
    return out
def work73(job):
    n,items=job
    raw=batch(ROOT/sha(n.encode())[:16],sorted({v for i,snaps in items for s in snaps for v in s}))
    out=[]
    for i,snaps in items:
        f=[]
        for j in (0,1):
            q,c,*rest=[raw[s[j]] for s in snaps]
            others=tuple(len(diff56(raw[snaps[1][1-j]],raw[s[1-j]])) for s in snaps[2:])
            f.extend(recur(c,q,tuple(rest),others))
        out.append((i,np.array(f,np.float16).reshape(-1,42)))
    return out
def generate56(jobs,pool,t):
    path=R/f'recur73_{t}.npz'
    if path.exists():return
    out=sorted(v for a in pool.map(work73,jobs) for v in a)
    assert all(i==j for i,(j,f) in enumerate(out))
    x=np.concatenate([f for i,f in out])
    base=R/f'frame52_{int(t[5:]):03d}.npz' if str(t).startswith('train') else R/f'style44_{t}.npz'
    np.testing.assert_array_equal(np.load(base)['size'],[len(f) for i,f in out])
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x);tmp.replace(path)
    print(t,x.shape,flush=True)
def training(pool):
    sources=[json.loads(line) for line in open(R/'large52.jsonl')]
    for j in range(34):
        jobs=[];idx=0
        for name,data in sources[150*j:150*j+150]:
            rows=[]
            for p,h,ids in data:
                for k in (1,2):
                    rows.append((idx,h[:1]+h[k:k+4]))
                    idx+=1
            if data:jobs.append((name,rows))
        generate56(jobs,pool,f'train{j}')
if __name__=='__main__':
    from dev40 import VALID,rows36,candidate,TRAIN,learn33
    learn33.init()
    with ProcessPoolExecutor(5) as pool:
        for t in (*VALID,*TRAIN):
            jobs=defaultdict(list)
            for i,r in enumerate(rows36(t)):
                k=r['ids'].index(candidate(r))
                ordered=[-1,k]+[j for j in range(4) if j!=k]
                jobs[r['repo']].append((i,[r['blobs'][2*j+2:2*j+4] for j in ordered]))
            generate56(jobs.items(),pool,t)
        training(pool)

