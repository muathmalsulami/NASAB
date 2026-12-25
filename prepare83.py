from prepare52 import *
from recurrence73 import recur,diff56
from episodes76 import feature76
from clock37 import per_dir
from trajectory78 import tables,dirs,observe78
from cadence69 import counts
def work83(job):
    name,items=job
    if not items:return []
    p=ROOT/sha(name.encode())[:16]
    cache={}
    tables(p,[v+':'+d for paths,h,ids in items for d in dirs(dict(paths=paths))[0] for v in ids[:6]],cache)
    raw=batch(p,sorted({v for paths,h,ids in items for s in h[:6] for v in s}))
    elapsed=dict(counts((name,[(i,ids[:6]) for i,(_,_,ids) in enumerate(items)])))
    rows=[];pairs={}
    for idx,(paths,h,ids) in enumerate(items):
        snapshots=[tuple(raw[v] for v in s) for s in h[:6]]
        for off in (1,2):
            panel=[ids[0]]+ids[off:off+4]
            snaps=[snapshots[0]]+snapshots[off:off+4]
            counts83=[];style=[]
            for u,v in EDGES:
                a,b=sorted([snaps[u],snaps[v]])
                if (a,b) not in pairs:
                    pairs[a,b]=(pair_metrics(a,b),feature76(a,b))
                m,s=pairs[a,b]
                counts83.append(m);style.append(s)
            tree=np.zeros(160)
            for d in dirs(dict(paths=paths))[0]:
                omit={v[len(d)+bool(d):].split('/')[0].encode() for v in paths if not d or v.startswith(d+'/')}
                tree+=per_dir([cache[q+':'+d][1] for q in panel],omit)
            role=observe78(paths,panel,cache)
            code=lexical(snaps[1],snaps[0],snapshots[1])
            sy=describe49(snaps[1],snaps[0])
            assert np.array_equal(code[:,0],sy[:,0])
            recent=[]
            for k in (0,1):
                a,b,*rest=[s[k] for s in snaps]
                other=tuple(len(diff56(snaps[1][1-k],s[1-k])) for s in snaps[2:])
                recent.extend(recur(b,a,tuple(rest),other))
            gram=np.c_[code,sy[:,1:],np.asarray(recent,np.float16).reshape(-1,42)]
            rows.append((counts83,style,tree,role,gram,elapsed[idx]))
    return rows
def encode83(j,items,pool):
    path=R/f'frame83_{j:03d}.npz'
    digest=sha(json.dumps(items).encode())
    if path.exists():
        with np.load(path) as z:assert str(z['digest'])==digest
        return
    rows=[v for part in pool.map(work83,items) for v in part]
    assert len(rows)==2*sum(len(c) for n,c in items)
    raw,style,tree,role,nodes,gap=zip(*rows)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,digest=digest,raw=np.log1p(raw).astype('f'),style=np.array(style,np.float16),trees=np.array(tree,'f'),roles=np.array(role,np.float16),data=np.concatenate(nodes),size=list(map(len,nodes)),gap=gap[::2])
    tmp.replace(path)
    print(j,len(rows),flush=True)
if __name__=='__main__':
    import time
    start=0
    with ProcessPoolExecutor(5) as pool, open(R/'extra83.jsonl') as source:
        while start<5076:
            items=[]
            for _ in range(min(150,5076-start)):
                deadline=time.monotonic()+180
                while True:
                    pos=source.tell()
                    line=source.readline()
                    if line.endswith('\n'):break
                    source.seek(pos)
                    if time.monotonic()>deadline:raise TimeoutError(start)
                    time.sleep(3)
                items.append(json.loads(line))
            encode83(start//150,items,pool)
            start+=len(items)

