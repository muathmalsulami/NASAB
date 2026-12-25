"""Shared candidate generator and code-only features. No annotation parser."""
from .raw import *
import numpy as np
from functools import lru_cache
FEATURES='bm25 token4 alpha8 shape8 size_ratio key_dice lexical_lcs alpha_lcs shape_lcs exact alpha_exact same_name name_parts same_parent parent_parts source_refs target_refs refs_delta support support_rate source_votes target_votes donor_votes kind_class kind_method'.split()
def lcs(a,b):
    """Exact longest common subsequence Dice via a bit-parallel row."""
    if a==b:return 1.
    if len(a)>len(b):a,b=b,a
    masks={}
    for j,x in enumerate(b):masks[x]=masks.get(x,0)|(1<<j)
    state=0
    for x in a:
        z=masks.get(x,0)|state
        state=z&~(z-((state<<1)|1))
    return 2*state.bit_count()/(len(a)+len(b))
def top(scores,k):
    if len(scores)<=k:return np.argsort(-scores,kind='stable')
    boundary=np.partition(scores,-k)[-k]
    hi=np.flatnonzero(scores>boundary)
    return np.concatenate((hi[np.argsort(-scores[hi],kind='stable')],np.flatnonzero(scores==boundary)[:k-len(hi)]))
class Index:
    def __init__(self,docs,field):
        self.n=len(docs)
        self.field=field
        self.length=np.array([len(getattr(u,field)) for u in docs],dtype=float)
        lists=defaultdict(list)
        for i,u in enumerate(docs):
            for g in getattr(u,field):lists[g].append(i)
        self.post={}
        self.weight={}
        if field=='words':
            size=np.array([len(u.raw) for u in docs])
            norm=1.5*(.25+.75*size/size.mean())
        for g,ids in lists.items():
            ix=np.asarray(ids,dtype=np.int32)
            self.post[g]=ix
            if field=='words':
                tf=np.array([docs[i].words[g] for i in ids])
                self.weight[g]=log((self.n+1)/(len(ids)+.5))*tf*2.5/(tf+norm[ix])
    def scores(self,u):
        data=getattr(u,self.field)
        if not data:return np.zeros(self.n)
        ids=np.concatenate([self.post[x] for x in data])
        if self.field=='words':
            w=np.concatenate([self.weight[x] for x in data])
            return np.bincount(ids,w,minlength=self.n)
        return 2*np.bincount(ids,minlength=self.n)/(self.length+len(data))
def retrieve(docs,per_view):
    fields=['words','shingles','renamed','skeleton']
    indices=[Index(docs,x) for x in fields]
    files=np.array([v.file for v in docs])
    for i,u in enumerate(docs):
        mask=files==u.file
        scores=[]
        selected=set()
        for idx in indices:
            s=idx.scores(u)
            if idx.field=='words':s=s/max(s[i],1e-9)
            s[mask]=-1
            selected.update(int(j) for j in top(s,per_view) if s[j]>=0)
            scores.append(s)
        yield u,[(docs[j],tuple(float(s[j]) for s in scores)) for j in sorted(selected)]
def search(units,per_view=10):
    """Evaluate every eligible unit, including unannotated definitions."""
    if len({u.uid for u in units})!=len(units):raise ValueError('duplicate unit ID')
    summarize(units)
    pool=[]
    support=Counter()
    files=Counter(u.file for u in units)
    votes=Counter()
    donor=Counter()
    for kind in ('function','method','class'):
        docs=sorted([u for u in units if u.kind==kind],key=lambda u:u.uid)
        if not docs:continue
        for u,cs in retrieve(docs,per_view):
            pool.append((u,cs))
            for f in {v.file for v,s in cs if max(s[1],s[2])>=.8}:
                support[u.file,f]+=1
                donor[f]+=1
            for v,s in cs:
                if max(s[1],s[2])>=.8:votes[v.uid]+=1
    for u,cs in pool:
        features=[]
        for v,s in cs:
            sup=support[u.file,v.file]-int(max(s[1],s[2])>=.8)
            features.append([*s,min(len(u.raw),len(v.raw))/max(len(u.raw),len(v.raw)),dice(u.keys,v.keys),
                lcs(u.raw,v.raw),lcs(u.alpha,v.alpha),lcs(u.shape,v.shape),u.raw==v.raw,u.alpha==v.alpha,
                u.name==v.name,dice(set(splitname(u.name)),set(splitname(v.name))),
                bool(u.parent and u.parent==v.parent),dice(set(splitname(u.parent)),set(splitname(v.parent))),
                v.central,u.central,v.central-u.central,log1p(sup),sup/files[v.file],
                log1p(votes[v.uid]),log1p(votes[u.uid]),log1p(donor[v.file]/files[v.file]),
                u.kind=='class',u.kind=='method'])
        yield u,[v.uid for v,s in cs],np.asarray(features,dtype=np.float64).reshape(-1,len(FEATURES))
