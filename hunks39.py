from fit37 import *
from nasab.fragment30 import NAME,IGNORE,scope
from rapidfuzz.distance import Levenshtein
from math import log1p
DEVELOP=(*VAL,'37','37b','38','38b')
@lru_cache(4096)
def parts(a,b):
    old,u=scope(a);new,v=scope(b)
    last=None;blocks=[]
    for op in Levenshtein.editops(old,new):
        if last is None or max(op.src_pos-last.src_pos,op.dest_pos-last.dest_pos)>2:blocks.append([])
        x=old[op.src_pos] if op.tag!='insert' else None
        y=new[op.dest_pos] if op.tag!='delete' else None
        blocks[-1].append((op.src_pos,op.dest_pos,x,y))
        last=op
    out=[]
    for block in sorted(blocks,key=len,reverse=True)[:24]:
        signs=set();words=set();scopes=set();changes=set();kinds=Counter()
        for i,j,x,y in block:
            if x is not None and u[i]:scopes.add(u[i])
            if y is not None and v[j]:scopes.add(v[j])
            r=x or b'';s=y or b''
            left=set(NAME.findall(r))-IGNORE;right=set(NAME.findall(s))-IGNORE
            words.update(left|right)
            signs.update((0,w) for w in left-right);signs.update((1,w) for w in right-left)
            kinds['white']+=r.strip()==s.strip()
            kinds['comment']+=r.strip().startswith(b'#') or s.strip().startswith(b'#')
            kinds['insert']+=x is None;kinds['delete']+=y is None
            kinds['import']+=b'import ' in r+s
            kinds['chars']+=len(r)+len(s)
            changes.add((r.strip(),s.strip()))
        out.append(((signs,words,scopes,changes),block,kinds))
    return out

def block_features(old,q):
    sides=[parts(a,b) for a,b in zip(old,q)]
    totals=[[Counter(w for sets,_,_ in side for w in sets[k]) for k in range(4)] for side in sides]
    mass=[sum(len(b) for _,b,_ in side) for side in sides]
    features=[];blocks=[]
    for i,side in enumerate(sides):
        for sets,b,kinds in side:
            n=len(b);j=1-i
            pos=b[0][0]
            gaps=[abs(t[0][0]-pos) for _,t,_ in side if t is not b]
            row=[log1p(n),log1p(mass[i]-n),log1p(mass[j]),n/max(1,mass[i]),log1p(len(side)),log1p(len(sides[j])),
                 log1p(min(gaps,default=0)),log1p(max(gaps,default=0)),pos/max(1,len(scope(old[i])[0])),
                 log1p(kinds['chars']/n)]
            row.extend(kinds[k]/n for k in ('white','comment','insert','delete','import'))
            for k,items in enumerate(sets):
                across=totals[j][k];local=totals[i][k]
                size=max(1,len(items));hit=sum(w in across for w in items)
                row.extend([log1p(len(items)),log1p(hit),hit/size,sum(local[w]>1 for w in items)/size,
                    sum(local[w]==1 and w not in across for w in items)/size])
            features.append(row);blocks.append((i,b))
    if not blocks:return [[0.]*35],[(0,[])]
    return features,blocks

def weak_labels(old,q,parent,blocks):
    if parent is None:return [-1]*len(blocks)
    removed=[{op.src_pos for op in Levenshtein.editops(scope(a)[0],scope(b)[0]) if op.tag!='insert'} for a,b in zip(old,parent)]
    added=[{op.dest_pos for op in Levenshtein.editops(scope(a)[0],scope(b)[0]) if op.tag!='delete'} for a,b in zip(parent,q)]
    out=[]
    for k,block in blocks:
        votes=[i in removed[k] for i,j,x,y in block if x is not None and x.strip()]
        votes.extend(j not in added[k] for i,j,x,y in block if y is not None and y.strip())
        out.append(sum(votes)/len(votes) if votes else -1)
    return out

def work39(job):
    repo,items=job
    keys=sorted({b for i,ids,dig,target in items for b in ids+target})
    blobs=batch(ROOT/sha(repo.encode())[:16],keys)
    out=[]
    for i,ids,dig,target in items:
        raw=[blobs[b] for b in ids]
        assert list(map(sha,raw))==dig
        features,blocks=block_features(raw[2:],raw[:2])
        labels=weak_labels(raw[2:],raw[:2],[blobs[t] for t in target] if target else None,blocks)
        out.append((i,features,labels))
    return out

def build39(rows,tag,training=False):
    if training and tag not in TRAIN:raise ValueError('reserved data')
    parents={}
    if training:
        for t in rows:
            if t['steps']==1:
                j=t['ids'].index(t['truth'])
                parents[t['repo'],t['commit']]=t['blobs'][2+2*j:4+2*j]
    jobs=defaultdict(list)
    for i,t in enumerate(rows):
        k=t['ids'].index(candidate(t))
        ix=[0,1,2+2*k,3+2*k]
        target=parents[t['repo'],t['commit']] if training else []
        jobs[t['repo']].append((i,[t['blobs'][j] for j in ix],[t['digests'][j] for j in ix],target))
    with ThreadPoolExecutor(5) as pool:
        data=sorted(item for g in pool.map(work39,jobs.items()) for item in g)
    np.savez_compressed(R/f'hunks39_{tag}.npz',x=np.concatenate([f for i,f,l in data]),target=np.concatenate([l for i,f,l in data]),
        size=[len(l) for i,f,l in data],digest=[sha(str(t['digests']).encode()) for t in rows])
    print(tag,len(rows),flush=True)

if __name__=='__main__':
    learn33.init()
    for t in (*TRAIN,*DEVELOP,4,7):build39(rows36(t),t,t in TRAIN)
