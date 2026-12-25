"""Oracle ranking diagnostics only. Expected errors with randomization within ties."""
import numpy as np
from scipy.stats import rankdata

def match(good,score,present,recall,weight=None):
    y=np.asarray(good,dtype=bool)
    s=np.asarray(score,dtype=float)
    w=np.ones(len(y)) if weight is None else np.asarray(weight,dtype=float)
    if not np.isfinite(s).all() or not 0<recall<=1:raise ValueError('invalid ranking')
    t=recall*np.dot(present,w)
    if t<=0:return None
    order=np.argsort(-s,kind='stable')
    g=y[order];v=w[order]
    ends=np.r_[np.flatnonzero(np.diff(s[order])),len(g)-1]
    tp=np.r_[0,np.cumsum(g*v)[ends]]
    fp=np.r_[0,np.cumsum((~g)*v)[ends]]
    k=np.searchsorted(tp,t)
    if k==len(tp):return None
    frac=(t-tp[k-1])/(tp[k]-tp[k-1])
    errors=fp[k-1]+frac*(fp[k]-fp[k-1])
    return dict(correct=t,wrong=errors,error=errors/(t+errors),coverage=(t+errors)/sum(w))

def scores(rows,p):
    j=p[:,:4].argmax(axis=1)
    return [r['ids'][i] for r,i in zip(rows,j)],p[np.arange(len(j)),j]

def labels(rows,ids):
    return np.array([r['truth']==k for r,k in zip(rows,ids,strict=True)]),np.array([bool(r['truth']) for r in rows])

def bands(rows,ids,s):
    y,p=labels(rows,ids)
    for group,mask in [('all',[True]*len(rows)),('side',[bool(r['side']) for r in rows]),
                       ('parallel',[r['parallel'] for r in rows]),
                       *[('gap'+str(k),[r['gap']==k for r in rows]) for k in (1,2,3)]]:
        for r in (.2,.35,.5):
            v=match(y,s,p,r,mask)
            if v:yield dict(group=group,recall=r,n=sum(mask),**v)
