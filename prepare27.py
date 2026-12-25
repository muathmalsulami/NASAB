from bench26 import *
from confirm26 import holdout as second
from broker17 import batch
from nasab.motif27 import coherence
from concurrent.futures import ThreadPoolExecutor

def known():
    return previous()+[load(R/'cal25.json'),holdout(),second()]
def raw(rows,root):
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
            out.append((i,coherence(data[:2],data[2:])))
        return out
    with ThreadPoolExecutor(6) as pool:
        return np.stack([v for i,v in sorted(t for sub in pool.map(one,jobs.items()) for t in sub)])
if __name__=='__main__':
    for j,r in enumerate(known()):
        d=np.load(R/f'learn{26 if j<5 else 27}_{j}.npz')
        assert np.array_equal(d['y'],targets(r))
        x=raw(r,Path(sys.argv[1]))
        np.savez_compressed(R/f'aux27_{j}.npz',x=x,depth=labels(r),group=[t['commit'] for t in r])
        print(j,x.shape,flush=True)
