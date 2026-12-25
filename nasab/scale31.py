"""Infer typical edit scales from unlabeled reference snapshots only."""
from functools import lru_cache
from itertools import permutations,combinations
import numpy as np
from .fragment30 import scope,Levenshtein
from scipy.special import softmax

@lru_cache(maxsize=8192)
def distance(a,b):
    if a==b:return (0,0,0,0)
    if a>b:return distance(b,a)
    x,y=scope(a)[0],scope(b)[0]
    ops=Levenshtein.editops(x,y)
    clusters=int(bool(ops));mass=0;last=None
    for op in ops:
        if last and max(op.src_pos-last.src_pos,op.dest_pos-last.dest_pos)>3:clusters+=1
        mass+=max(len(x[op.src_pos]) if op.tag!='insert' else 0,len(y[op.dest_pos]) if op.tag!='delete' else 0)
        last=op
    return len(ops),clusters,mass,abs(len(a)-len(b))

edges=list(combinations(range(4),2))
paths=np.array([[edges.index(tuple(sorted((u,v)))) for u,v in zip(p,p[1:])] for p in permutations(range(4)) if p[0]<p[-1]])
def measures(a,b):
    return [distance(u,v) for u,v in zip(a,b,strict=True)]

def scale31(q,refs):
    if len(refs)!=4:raise ValueError('four snapshots required')
    d=np.asarray([measures(refs[i],refs[j]) for i,j in edges],float)
    query=np.asarray(measures(q,refs[0]),float)
    costs=np.log1p(d[:,:,0]).sum(1)
    costs/=max(np.mean(costs),.01)
    weights=np.bincount(paths.ravel(),weights=softmax(-5*costs[paths].sum(1)).repeat(3),minlength=6)
    mask=d[:,:,0]>0
    both=mask.all(1)
    active=weights[:,None]*mask
    prev=np.log1p(d)
    now=np.log1p(query)
    # Pool one pseudo-observation across files when one reference never changes.
    mu=(prev*active[:,:,None]).sum(0)
    center=mu.sum(0)/max(active.sum(),1.)
    typical=(mu+center)/(active.sum(0)[:,None]+1)
    delta=now-typical
    ratio=(np.log1p(query.sum(0))-(weights@np.log1p(d.sum(1)))/3)
    qspread=np.abs(now[0]-now[1])
    spread=abs(prev[:,0]-prev[:,1])
    together=weights*both
    excess=qspread-(together@spread+1)/(1+together.sum())
    rel=(now[None]>prev)*active[:,:,None]
    rank=(rel.sum(0)+.5)/(1+active.sum(0)[:,None])
    out=[together.sum()/3,weights[:3].sum(),np.min(active.sum(0)),np.std(weights)]
    for a in (now,typical,delta,rank):
        out.extend(np.sort(a,axis=0).ravel())
    return np.r_[out,ratio,qspread,excess,np.abs(delta[0]-delta[1])]
