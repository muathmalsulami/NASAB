"""Cross-file edit coincidence features. No project or history labels used."""
from collections import defaultdict,Counter
from cases12 import Path,load,save,sha,sys,batch,re
import math
def words(b):
    return Counter(re.findall(rb'\b[A-Za-z_]\w{2,}\b',b))
def overlap(a,b):
    return sum((a&b).values())/max(1,sum((a|b).values()))
def coupling(q,refs):
    a,b=map(words,q)
    out=[]
    for row in refs:
        x,y=map(words,row)
        add=a-x,b-y
        sub=x-a,y-b
        s,t=add[0]+sub[0],add[1]+sub[1]
        out.append([overlap(*add)+overlap(*sub),overlap(s,t),math.log1p(sum((s&t).values())),
            math.log1p(sum((s|t).values())),overlap(add[0],sub[1])+overlap(add[1],sub[0])])
    return out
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
            if [sha(b) for b in raw]!=r['digests']:raise ValueError(n)
            r['joint']=coupling(raw[:2],[raw[j:j+2] for j in range(2,10,2)])
    save('results/'+which+'13.json',d)
