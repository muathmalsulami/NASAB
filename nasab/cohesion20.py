"""Group local edits into changes linked by shared code words. No historical IDs."""
import re,math
from collections import Counter
from functools import lru_cache
import numpy as np
from rapidfuzz.distance import Levenshtein
WORD=re.compile(rb'[A-Za-z_]\w{2,}')
IGNORE=set(b'and not or if elif else def return from import self cls class for while try except raise None True False str int float dict list pass with super assert async await'.split())

@lru_cache(maxsize=256)
def chunks(q,r):
    a=r.splitlines();b=q.splitlines()
    out=[];prev=None
    for op in Levenshtein.editops(a,b):
        if prev is None or max(op.src_pos-prev.src_pos,op.dest_pos-prev.dest_pos)>3:
            out.append([set(),set(),0,op.dest_pos])
        if op.tag!='insert':out[-1][0].update(set(WORD.findall(a[op.src_pos]))-IGNORE)
        if op.tag!='delete':out[-1][1].update(set(WORD.findall(b[op.dest_pos]))-IGNORE)
        out[-1][2]+=1
        prev=op
    return out

def link(query,ref):
    groups=[chunks(q,r) for q,r in zip(query,ref)]
    items=[(j,old|new,old^new,n,pos) for j,g in enumerate(groups) for old,new,n,pos in g]
    # Bound cost for large refactors. Preserve largest edits first.
    items=sorted(items,key=lambda x:-x[3])[:80]
    total=max(1,sum(t[3] for t in items))
    features=[math.log1p(len(items)),math.log1p(total)]
    for col in (1,2):
        n=len(items)
        ids=list(range(n))
        degree=[0]*n;cross=[0]*n
        strengths=[0.]*n
        count=Counter(v for t in items for v in t[col])
        def root(i):
            while ids[i]!=i:i=ids[i]
            return i
        for i,t in enumerate(items):
            for j in range(i):
                u=items[j]
                common=t[col]&u[col]
                if not common:continue
                ids[root(i)]=root(j)
                degree[i]+=1;degree[j]+=1
                if t[0]!=u[0]:
                    cross[i]+=1;cross[j]+=1
                    v=sum(1/count[k] for k in common)
                    strengths[i]=max(strengths[i],v);strengths[j]=max(strengths[j],v)
        mass=Counter();arms={}
        for i,t in enumerate(items):
            mass[root(i)]+=t[3]
            arms.setdefault(root(i),set()).add(t[0])
        disconnected=[m for k,m in mass.items() if len(arms[k])==1]
        features.extend([math.log1p(len(mass)),max(mass.values(),default=0)/total,
            sum(disconnected)/total,math.log1p(len(disconnected)),max(disconnected,default=0)/total,
            sum(d==0 for d in degree)/max(n,1),sum(d==0 for d in cross)/max(n,1),
            sum(t[3] for i,t in enumerate(items) if cross[i])/total,
            math.log1p(sum(strengths)),sum(t[3]==1 and degree[j]==0 for j,t in enumerate(items))/max(1,n)])
    return np.asarray(features)

def cohesion(query,refs,pairs):
    raw=np.array(pairs)[:,:,[0,1,2,4]].sum(axis=(0,2))
    a,b=raw.argsort(kind='stable')[:2]
    x=link(query,refs[a])
    y=link(query,refs[b])
    z=link(refs[a],refs[b])
    return np.r_[x,y-x,z,x-z].tolist()
