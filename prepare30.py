from bench29 import *
from nasab.fragment30 import evidence30
from nasab.sync29 import sync
from broker17 import batch
from concurrent.futures import ThreadPoolExecutor
def read30(rows,root,full=False):
    jobs=defaultdict(list)
    for i,r in enumerate(rows):
        k=r['ids'].index(candidate(r))
        ids=[0,1]+[2+2*j+i for j in [k]+[v for v in range(4) if v!=k] for i in range(2)]
        jobs[r['repo']].append((i,[r['blobs'][j] for j in ids],[r['digests'][j] for j in ids]))
    def one(job):
        n,group=job
        blobs=batch(root/sha(n.encode())[:16],sorted({b for _,keys,_ in group for b in keys}))
        out=[]
        for i,keys,d in group:
            data=[blobs[k] for k in keys]
            if list(map(sha,data))!=d:raise ValueError(n)
            f=evidence30(data[:2],data[2:4],[data[j:j+2] for j in (4,6,8)])
            if full:f=np.r_[coherence(data[:2],data[2:4]),sync(data[:2],data[2:4]),f]
            out.append((i,f))
        return out
    with ThreadPoolExecutor(6) as pool:
        return np.stack([v for i,v in sorted(t for sub in pool.map(one,jobs.items()) for t in sub)])


if __name__=='__main__':
    for j,r in enumerate(known()+[testrows()]):
        assert np.array_equal(panel(j)['commit'],[v['commit'] for v in r])
        a=read30(r,Path(sys.argv[1]))
        np.save(R/f'frag30_{j}.npy',a)
        print(j,a.shape,flush=True)
