from clock37 import fetch as trees52
from edges41 import pair_metrics,EDGES
from cases12 import batch,sha,Path
from style44 import describe as lexical
from syntax49 import describe49
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
ROOT=Path('../../work/git12')
R=Path('results')
def work52(item):
    n,data=item
    if not data:return []
    p=ROOT/sha(n.encode())[:16]
    b=batch(p,sorted({h for pair,hist,ids in data for s in hist for h in s}))
    jobs=[];results=[]
    for pair,hist,ids in data:
        snaps=[[b[t] for t in hx] for hx in hist]
        row=[]
        for offset in (1,2):
            order=[0,*range(offset,offset+4)]
            jobs.append((len(jobs),dict(paths=pair,commit=ids[0],ids=ids[offset:offset+4]),ids[offset]))
            metrics=[pair_metrics(snaps[order[i]],snaps[order[j]]) for i,j in EDGES]
            x=lexical(snaps[offset],snaps[0],snaps[1])
            h=describe49(snaps[offset],snaps[0])
            assert np.array_equal(x[:,0],h[:,0])
            row.append((metrics,np.c_[x,h[:,1:]]))
        results.extend(row)
    aux=trees52((n,jobs))
    return [(results[i][0],np.sum(a,axis=0),results[i][1]) for i,a in aux]
def encode_chunk(j,items,pool):
    path=R/f'frame52_{j:03d}.npz'
    digest=sha(json.dumps(items).encode())
    if path.exists():
        with np.load(path) as z:assert str(z['digest'])==digest
        return
    rows=[];groups=[]
    for (n,data),res in zip(items,pool.map(work52,items),strict=True):
        assert len(res)==2*len(data)
        rows.extend(res)
        groups.extend([sha(n.split('/')[0].lower().encode())[:16]]*len(res))
    raw,trees,h=zip(*rows)
    temp=path.with_suffix('.part.npz')
    np.savez_compressed(temp,raw=np.log1p(np.stack(raw)).astype('f'),trees=np.stack(trees).astype('f'),size=list(map(len,h)),data=np.concatenate(h),digest=digest,groups=groups)
    temp.replace(path)
    print(j,len(rows),flush=True)
if __name__=='__main__':
    import time
    start=0
    with ProcessPoolExecutor(5) as pool, open(R/'large52.jsonl') as source:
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
            encode_chunk(start//150,items,pool)
            start+=len(items)
