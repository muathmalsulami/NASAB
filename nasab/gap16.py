"""Size-conditioned binary mutation channels and a latent topology prior."""
from itertools import combinations, product
import numpy as np
from scipy.special import logsumexp,softmax
from .generative15 import WIDTH,log_bit

EDGES=list(combinations(range(4),2))
# For four vertices, three edges with no isolated vertex form a tree.
TREES=[e for e in combinations(range(6),3) if len({i for j in e for i in EDGES[j]})==4]
DEG=np.array([[sum(i in EDGES[j] for j in e) for i in range(4)] for e in TREES])
MASKS=np.array([[1,0],[0,1],[1,1]])
def leaves(cost,branch):
    energy=np.stack([sum(cost[:,i,j] for i,j in (EDGES[k] for k in e)) for e in TREES],axis=1)
    use=(DEG.max(axis=1)<=2)|branch
    leaf=(DEG[use]==1).astype(float)
    return softmax(-energy[:,use],axis=1)@(leaf/leaf.sum(axis=1,keepdims=True))

def arrays(rows,size):
    d=np.asarray([r['distances'] for r in rows])
    length=np.asarray([r['lengths'] for r in rows]).reshape(-1,5,2)
    # Fixed exposure per panel, based solely on the references.
    scale=(np.median(length[:,1:],axis=1)/8192)**(.5 if size is True else float(size))
    return d,scale

def fit_channel(train,size):
    d,s=arrays(train,size)
    direct=[];past=[];masks=np.ones(3)
    for r,x,v in zip(train,d,s):
        if r['truth'] is not None:direct.extend(x[0,1+r['ids'].index(r['truth'])]/v)
        used={1}
        while len(used)<4:
            _,i,j=min((sum(x[i,j]/v),i,j) for i in used for j in set(range(1,5))-used)
            used.add(j)
            a,b=x[i,j]
            if a+b:
                masks[2 if min(a,b) else int(b>0)]+=1
                past.extend(t for t in x[i,j]/v if t>0)
    # Discrete quadrature over per-file edit intensity.
    return np.maximum(.1,np.quantile(direct,[.08,.28,.5,.72,.92])),np.median(past),masks/masks.sum()

def paths(k,prior):
    # Collapse different orders of the same edit masks into their counts.
    pm={(0,0):1.}
    for _ in range(k):
        nxt={}
        for (i,j),w in pm.items():
            for (a,b),p in zip(MASKS,prior):
                key=i+a,j+b
                nxt[key]=nxt.get(key,0)+p*w
        pm=nxt
    return pm

def evidence(obs,scale,params,depth):
    rates,bg,prior=params
    # Poisson toggles of parity bits give flip probability (1-exp(-2*lambda))/2.
    # Conditional on counts, both paths marginalize their own direct rate.
    ll=[]
    parts={}
    for t in range(depth+1):
        intensity=scale[:,:,None]*(rates+t*bg)/WIDTH
        prob=-.5*np.expm1(-2*intensity)
        parts[t]=logsumexp(log_bit(obs[:,:,:,None],prob[:,None,:,:]),axis=-1)-np.log(len(rates))
    for k in range(depth+1):
        ll.append(logsumexp([np.log(w)+parts[i][:,:,0]+parts[j][:,:,1] for (i,j),w in paths(k,prior).items()],axis=0))
    return np.stack(ll,axis=2)

def features(rows,params,size=True,branch=True,depth=3):
    d,s=arrays(rows,size)
    cost=np.log1p(d[:,1:,1:]/s[:,None,None,:]).sum(axis=-1)
    leaf=leaves(cost,branch)
    L=evidence(d[:,0,1:],s,params,depth)
    mix=logsumexp(np.log(np.maximum(leaf,1e-200))[:,:,None]+L,axis=1)
    prior=.5**np.arange(depth)
    hidden=logsumexp(mix[:,1:]+np.log(prior/prior.sum()),axis=1)
    posterior=softmax(np.column_stack([np.log(np.maximum(leaf,1e-200))+L[:,:,0],hidden]),axis=1)
    x=(d[:,0,1:]/s[:,None,:])
    j=x.sum(axis=2).argmin(axis=1)
    near=x[np.arange(len(j)),j]
    diff=np.sort(x.sum(axis=2),axis=1)
    entropy=-np.sum(leaf*np.log(np.maximum(leaf,1e-200)),axis=1)
    signals=np.column_stack([np.clip(hidden-mix[:,0],-15,15),np.log1p(-mix[:,0]),
        entropy,leaf[np.arange(len(j)),j],np.log1p(np.sort(near,axis=1)),
        np.log1p(diff[:,1])-np.log1p(diff[:,0]),np.log1p(near.sum(axis=1))])
    return signals,posterior


def elasticity(train):
    d,_=arrays(train,False)
    pairs=[]
    for r,x in zip(train,d):
        if r['truth'] is None:continue
        length=np.median(np.array(r['lengths']).reshape(5,2)[1:],axis=0)
        obs=x[0,1+r['ids'].index(r['truth'])]
        pairs.extend(zip(np.log(length),np.log(np.maximum(obs,1))))
    u,v=np.array(pairs).T
    return float(np.clip(np.polyfit(u,v,1)[0],0,1))
