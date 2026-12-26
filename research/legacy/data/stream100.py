from micro98 import *
import keyword
SYMBOLS=sorted(set([s.encode() for s in keyword.kwlist]+b"""self cls super print len str int dict list set range zip float Exception ValueError TypeError open tuple bytes bool property staticmethod classmethod object hasattr getattr isinstance enumerate format os sys re logging pytest np pd __init__ __name__ __main__ __all__ main test""".split()+[bytes([k]) for k in range(33,127) if not chr(k).isalnum()]+[b'\n']))
VOC={v:j+1 for j,v in enumerate(SYMBOLS)}
@lru_cache(16384)
def token(w):
    if w in VOC:return VOC[w]
    return len(VOC)+1+int(w.isdigit())+2*int(w.isupper())+4*int(b'_' in w)+8*int(w[0:1].isupper())
@lru_cache(2048)
def diff(a,b):
    x=tokens(a)[1];y=tokens(b)[1]
    changed=[set(),set()]
    stream=[]
    for ix,(i,j,k,l) in enumerate(edits(a,b)):
        for side,(seq,u,v) in enumerate(((x,i,j),(y,k,l))):
            changed[side].update(seq[u:v])
            for p in range(max(0,u-1),min(len(seq),v+1)):
                stream.append((side,p,seq[p],ix,p<u,p>=v))
    return changed,stream
def encode(files,mid=None):
    q,c,*refs=files
    data=[diff(a,b) for a,b in zip(c,q)]
    features=np.zeros((2,96,13),np.uint8)
    targets=np.full((2,96),-1,np.int8)
    for arm,(change,stream) in enumerate(data):
        old,new=c[arm],q[arm]
        if mid:
            lost={i for u,v,_,_ in edits(old,mid[arm]) for i in range(u,v)}
            fresh={i for _,_,u,v in edits(mid[arm],new) for i in range(u,v)}
        counts=[tokens(t)[3] for t in (old,new)]
        past=[tokens(t[arm])[3] for t in refs]
        affected=[diff(old,t[arm])[0] for t in refs]
        other=data[1-arm][0]
        order=range(len(stream)) if len(stream)<=96 else np.linspace(0,len(stream)-1,96,dtype=int)
        last=-1
        for n,idx in enumerate(order):
            side,p,w,ix,left,right=stream[idx]
            f=[token(w),side+2*left+4*right,ix!=last,min(15,len(w)),min(15,counts[side][w]),min(15,counts[1-side][w]),
               w in change[1-side],w in other[side],w in other[1-side],sum(w in r for r in past),
               sum(r[w]!=counts[0][w] for r in past),sum(w in r[side] for r in affected),sum(w in r[1-side] for r in affected)]
            features[arm,n]=f
            last=ix
            if mid and not (left or right):targets[arm,n]=int(p not in fresh if side else p in lost)
    return features,targets
def work(job):
    repo,rows=job
    b=batch(ROOT/sha(repo.encode())[:16],sorted({key for i,h,m in rows for z in h+[m] for key in z}))
    return [(i,*encode([[b[v] for v in u] for u in h],[b[v] for v in m])) for i,h,m in rows]
def build(pool,jobs,t):
    path=R/f'stream100_{t}.npz'
    if path.exists():return
    vals=sorted(k for g in pool.map(work,jobs) for k in g)
    assert all(i==j for i,(j,*_) in enumerate(vals))
    x,y=[np.stack(a) for a in list(zip(*vals))[1:]]
    if str(t).startswith('train'):assert y[::2].max()<=0
    else:assert y.max()==-1
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x,y=y);tmp.replace(path)
    print(t,len(y),flush=True)
def jobs100(rows):
    from dev40 import candidate
    jobs=defaultdict(list)
    for i,r in enumerate(rows):
        k=r['ids'].index(candidate(r))
        order=[-1,k]+[j for j in range(4) if j!=k]
        jobs[r['repo']].append((i,[r['blobs'][2*j+2:2*j+4] for j in order],[]))
    return jobs.items()
if __name__=='__main__':
    from dev40 import VALID,TRAIN,rows36,learn33
    with ProcessPoolExecutor(8) as pool:
        src=[json.loads(line) for line in open(R/'large52.jsonl')]
        for j in range(34):
            jobs=[];i=0
            for name,data in src[j*150:j*150+150]:
                rows=[]
                for paths,h,ids in data:
                    for gap in (1,2):
                        rows.append((i,h[:1]+h[gap:gap+4],h[1]));i+=1
                if rows:jobs.append((name,rows))
            build(pool,jobs,f'train{j}')
        for t in VALID:build(pool,jobs100(rows36(t)),t)
        learn33.init()
        for t in TRAIN:build(pool,jobs100(rows36(t)),t)
