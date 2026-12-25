"""Implicit-threshold optimization and exact integral of false discovery rate."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from functools import lru_cache

@lru_cache(None)
def nodes(lo,hi,n):
    q,w=np.polynomial.legendre.leggauss(n)
    return (lo+hi)/2+(hi-lo)*q/2,w/2

def area(y,s,present,lo=.2,hi=.5):
    """Integrate FP/(TP+FP) over TP for randomized boundary ties."""
    order=np.argsort(-np.asarray(s),kind='stable')
    v=np.asarray(s)[order]
    good=np.asarray(y,dtype=float)[order]
    end=np.r_[np.flatnonzero(np.diff(v)),len(v)-1]
    tp=np.r_[0,np.cumsum(good)[end]]
    fp=np.r_[0,np.cumsum(1-good)[end]]
    a,b=np.sum(present)*np.array([lo,hi])
    if not 0<a<b or tp[-1]<b:return None
    l=np.maximum(tp[:-1],a);h=np.minimum(tp[1:],b)
    use=h>l
    # Over a tie block, TP + FP = m * TP + c.
    m=1+np.diff(fp)[use]/np.diff(tp)[use]
    c=fp[:-1][use]-(m-1)*tp[:-1][use]
    span=(h-l)[use]
    return np.sum((1-1/m)*span+c/(m*m)*np.log1p(m*span/(m*l[use]+c)))/(b-a)

def smooth(s,y,present,tau=.45,lo=.2,hi=.5,n=9):
    """Mean relaxed false discovery rate and its exact first derivative."""
    if tau<=0:raise ValueError('positive temperature required')
    pos=np.asarray(y,dtype=bool)
    recall,w=nodes(lo,hi,n)
    target=recall*sum(present)
    if target.max()>=pos.sum():raise ValueError('insufficient correct candidates')
    z=np.asarray(s,dtype=float)/tau
    p=z[pos,None]
    left=np.full(n,z.min()-45);right=np.full(n,z.max()+45)
    for _ in range(44):
        cut=(left+right)/2
        above=expit(p-cut).sum(axis=0)>target
        left=np.where(above,cut,left)
        right=np.where(above,right,cut)
    u=expit(z[:,None]-(left+right)/2)
    f=u[~pos].sum(axis=0)
    deriv=u*(1-u)/tau
    coeff=w*target/(target+f)**2
    grad=np.empty_like(z)
    grad[~pos]=deriv[~pos]@coeff
    # Implicit threshold response keeps the expected number of true positives fixed.
    ratio=deriv[~pos].sum(axis=0)/np.maximum(deriv[pos].sum(axis=0),1e-15)
    grad[pos]=-deriv[pos]@(coeff*ratio)
    return float(w@(f/(target+f))),grad

def optimize(x,y,present,anchor,reg=.05,tau=.45,lo=.2,hi=.5):
    def loss(beta):
        v,g=smooth(x@beta,y,present,tau,lo,hi)
        diff=beta-anchor
        return v+.5*reg*(diff@diff),x.T@g+reg*diff
    result=minimize(loss,anchor,jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-11})
    if not result.success:raise ArithmeticError(result.message)
    return result.x
