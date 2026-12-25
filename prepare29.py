from bench28 import *
from nasab.sync29 import sync
from broker17 import batch
from concurrent.futures import ThreadPoolExecutor
def read29(rows,root):
    jobs=defaultdict(list)
    for i,r in enumerate(rows):
        k=r['ids'].index(candidate(r))
        ids=[0,1,2+k*2,3+k*2]
        jobs[r['repo']].append((i,[r['blobs'][j] for j in ids],[r['digests'][j] for j in ids]))
    def one(job):
        n,group=job
        blobs=batch(root/sha(n.encode())[:16],sorted({b for _,keys,_ in group for b in keys}))
        out=[]
        for i,keys,d in group:
            data=[blobs[k] for k in keys]
            if list(map(sha,data))!=d:raise ValueError(n)
            out.append((i,np.r_[coherence(data[:2],data[2:]),sync(data[:2],data[2:])]))
        return out
    with ThreadPoolExecutor(6) as pool:
        return np.stack([v for i,v in sorted(t for sub in pool.map(one,jobs.items()) for t in sub)])

if __name__=='__main__':
    for j,r in enumerate(known()+[testrows()]):
        a=read29(r,Path(sys.argv[1]))
        np.testing.assert_array_equal(panel(j)['aux'],a[:,:30])
        np.save(R/f'sync29_{j}.npy',a[:,30:])
        print(j,len(r),flush=True)
