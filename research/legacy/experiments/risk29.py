import numpy as np

def frontier(s,y,p):
    # No randomization within ties, so these are deployable score boundaries.
    if not np.isfinite(s).all() or not p.any() or (y&~p).any():raise ValueError('bad panel')
    o=np.argsort(-s,kind='stable')
    ends=np.r_[np.where(np.diff(s[o]))[0],len(o)-1]
    hit=y[o].cumsum()[ends]
    wrong=ends+1-hit
    valid=np.flatnonzero(10*wrong<=ends+1)
    if not len(valid):return None,0.
    i=valid[-1]
    return float(s[o[ends[i]]]),float(hit[i]/p.sum())

def assess(use,y,p,owner):
    groups,ix=np.unique(owner,return_inverse=True)
    totals=np.stack([np.bincount(ix,weights=w) for w in (p,use,use&y,use&~y)],1)
    n=len(groups)
    w=np.random.default_rng(29).multinomial(n,np.ones(n)/n,5000)
    present,issued,tp,fp=(w@totals).T
    low=np.quantile(tp/np.maximum(present,1),.025)
    high=np.quantile(np.where(issued>0,fp/np.maximum(issued,1),1.),.975)
    return dict(issued=int(use.sum()),wrong=int(sum(use&~y)),recall=float(sum(use&y)/p.sum()),
                error=float(sum(use&~y)/use.sum()) if use.any() else None,low=float(low),high=float(high))
