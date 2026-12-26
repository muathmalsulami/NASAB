import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from pathlib import Path
from metrics17 import match
from threadpoolctl import threadpool_limits
R=Path('results')
tags='36 36b 36c 37 37b 38 38b 39 39b'.split()
def matrix():
    rows=[np.load(R/f'graphs41_{t}.npz') for t in tags]
    y,d=[np.concatenate([g[k] for g in rows]) for k in ['y','d']]
    grp=np.concatenate([np.full(len(g['y']),int(t[:2])) for g,t in zip(rows,tags)])
    owners=np.concatenate([np.load(R/f'meta40_{t}.npz')['owner'] for t in tags])
    v=np.load(R/'dev91.npz')
    s=v['score']
    cold=np.load(R/'cold64.npy')
    def dev(n):return np.load(R/f'dev{n}.npz')['scores']
    tm=dev(76)[:,1:].mean((0,1))
    al=dev(79)[:,-1].mean(0)
    basic=[v['base']-.7*tm-.2*al,tm,al,v['delta'],v['gain'],cold]
    stack=[dev(k).mean((0,1)) for k in (98,100,85,88,89)]
    stack.extend([dev(k)[:,-1].mean(0)-al for k in (92,96,104)])
    stack.extend([dev(93)[:,1:].mean((0,1))-tm,dev(90).mean((0,1))[0]])
    x=np.array(basic+stack).T
    return x,s,y,d,grp,owners,cold>=-2
def solve(x,s,y,mask,scale,reg):
    # Fit a two-parameter calibration before changing the order.
    center=x[mask].mean(0);sd=x[mask].std(0).clip(.01)
    z=((x-center)/sd).clip(-4,4)
    h=np.c_[s,np.ones_like(s)]
    def opt(c,offset,w,alpha):
        a=c[mask];b=offset[mask];t=y[mask]
        def obj(beta):
            q=b+a@beta
            return w@(np.logaddexp(q,0)-t*q)+.5*alpha*(beta@beta),a.T@(w*(expit(q)-t))+alpha*beta
        return minimize(obj,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B').x
    beta=opt(h,s*0,np.ones(mask.sum()),.1)
    p=h@beta
    loc=np.exp(-.5*((s[mask]-2.1)/scale)**2)
    w=opt(z,p,loc,reg)
    return (z@w)/max(.3,beta[0]),w
def run():
    x,s,y,d,group,own,active=matrix()
    def metric(p):
        return [round(100*match(y,p,d==1,r)['error'],3) for r in (.3,.35,.4)]
    print(metric(s))
    for a in (x[:,6:],x):
        for scale in (1,4):
            for reg in (50,250,1200):
                gain=np.zeros_like(s);weights=[]
                for k in np.unique(group):
                    hold=group==k
                    tr=active&~np.isin(own,own[hold])&(s>-3)
                    u,w=solve(a,s,y,tr,scale,reg)
                    weights.append(w);gain[hold&active]=u[hold&active]
                print(a.shape[1],scale,reg,metric(s+gain),round(gain.std(),3),flush=True)
            print(np.round(np.mean(weights,0),3))
if __name__=='__main__':
    with threadpool_limits(1):run()

