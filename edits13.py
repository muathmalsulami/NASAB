"""Measure the complexity of translating a candidate into the query."""
from augment13 import *
from nasab.risk12 import Levenshtein
import numpy as np

def signature(q,r):
    a,b=r.splitlines(),q.splitlines()
    ops=Levenshtein.editops(a,b)
    chunks=[]
    old=[]
    new=[]
    gaps=[]
    for op in ops:
        if chunks:
            gap=max(op.src_pos-prev.src_pos,op.dest_pos-prev.dest_pos)
            gaps.append(gap)
        if not chunks or gap>1:chunks.append(0)
        chunks[-1]+=1
        prev=op
        if op.tag!='insert':old.append(a[op.src_pos].strip())
        if op.tag!='delete':new.append(b[op.dest_pos].strip())
    x,y=b'\n'.join(old),b'\n'.join(new)
    # Separate repeated substitutions from disconnected changes.
    wx,wy=words(x),words(y)
    d=(wx-wy)+(wy-wx)
    sizes=[len(chunks),max(chunks,default=0),sum(chunks)-max(chunks,default=0),
           sum(g>3 for g in gaps),sum(g>15 for g in gaps),max(gaps,default=0),len(ops),
           len(set(old)),len(set(new)),len(x)+len(y),abs(len(x)-len(y)),len(d),sum(d.values())]
    return np.log1p(sizes),[overlap(wx,wy),sum(s.startswith(b'#') for s in old+new)/max(1,len(old)+len(new)),
            max(chunks,default=0)/max(len(ops),1),len(set(z.tag for z in ops))],(wx,wy,d)
def describe(query,refs):
    arr=[]
    for row in refs:
        left,right=[signature(q,r) for q,r in zip(query,row)]
        a,b=left[0],right[0]
        sim=[overlap(x,y) for x,y in zip(left[2],right[2])]
        arr.append(np.r_[a+b,abs(a-b),np.minimum(left[1],right[1]),np.maximum(left[1],right[1]),sim])
    return np.array(arr).tolist()

if __name__=='__main__':
    root=Path(sys.argv[1])
    which='hold' if '--hold' in sys.argv else 'dev'
    d=load('results/'+which+'13.json')
    groups=defaultdict(list)
    for r in d:groups[r['repo']].append(r)
    for n,items in groups.items():
        blobs=batch(root/sha(n.encode())[:16],sorted({k for r in items for k in r['blobs']}))
        for r in items:
            raw=[blobs[k] for k in r['blobs']]
            r['edits']=describe(raw[:2],[raw[j:j+2] for j in range(2,10,2)])
    save('results/'+which+'13.json',d)
