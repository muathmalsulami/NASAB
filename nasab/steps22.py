"""Ordinal edit-depth evidence and budget-constrained support reads."""
import numpy as np
from scipy.optimize import minimize
from .cohesion20 import cohesion
from .router21 import visible
from .multi13 import features
MAX=2097152
UNIT=5*(32768+2048)
RATE=.12

def trace(row):
    # Compare the observed difference to each of the six visible reference pairs.
    q=np.asarray(row['pairs'])[:,:,4]
    g=np.asarray(row['graphs'])
    i=features(row,'mean')[0]
    base=visible(row)
    gaps=g[:,*np.triu_indices(4,1)]
    excess=np.min((q[:,:,None]+q[:,None,:]-g)[:,*np.triu_indices(4,1)],axis=1)
    per=[]
    for d,h in zip(q,gaps):
        per.append(np.r_[np.log1p(100*d[i]),np.log((d[i]+.002)/(np.quantile(h,[.1,.5,.9])+.002)),
                         np.mean(h<d[i]),np.sort(d),np.mean(h==0)])
    changes=np.asarray(row['links'])
    return np.r_[base,np.sort(per,axis=0).ravel(),np.sort(excess),changes]

def catalog(row):
    # Only partitions visible in the directory listing, never query matches.
    i=features(row,'mean')[0]
    vals=[]
    for t in row['context']:
        ids=t['oids']
        vals.append([len(set(ids)),ids.count(ids[i])])
    return np.array([len(vals)]+sum((vals+[[0,0],[0,0]])[:2],[]),float)

def extra(row,exact=False):
    i=features(row,'mean')[0]
    out=[]
    for t in row['context']:
        v=np.asarray(t['matches'] if exact else t['evidence'])
        out.extend([v[i],*sorted(v),v[i]-v.min()])
    return np.array(out+[0.]*(12-len(out)))

def cdf(y):
    return (np.asarray(y)[:,None]<=np.arange(1,4)).astype(float)

def loss(p,y):
    return np.mean((p-cdf(y))**2,axis=1)

def pmf(p):
    return np.diff(np.c_[np.zeros(len(p)),p,np.ones(len(p))],axis=1)

def blend(x,y):
    def fun(w):
        e=np.tensordot(x,w,axes=1)-cdf(y)
        return np.mean(e**2)+.001*(w@w),2*np.mean(x*e[:,:,None],axis=(0,1))+.002*w
    n=x.shape[2]
    opt=minimize(fun,np.full(n,1/n),method='SLSQP',jac=True,bounds=[(0,1)]*n,
                 constraints={'type':'eq','fun':lambda w:w.sum()-1},options={'ftol':1e-10})
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x

def acquire(base,counts,priority,read,rate=RATE):
    # Reserve the worst-case payload before invoking a paid callback.
    base=np.asarray(base,dtype=int); slots=np.asarray(counts,dtype=int)
    if (base>MAX).any() or (base<0).any() or (slots<0).any() or (slots>2).any() or not 0<=rate<=1:
        raise ValueError('invalid budget')
    limit=int(rate*UNIT*sum(slots));left=limit
    cost=np.zeros(len(base),int); payload={}
    for j in np.argsort(-np.asarray(priority),kind='stable'):
        reserve=UNIT*slots[j]
        if not reserve or reserve>left or base[j]+reserve>MAX:continue
        value,price=read(j)
        if not 0<price<=reserve:raise ValueError('broker overcharge')
        cost[j]=price;left-=price;payload[j]=value
    return cost,payload,limit
