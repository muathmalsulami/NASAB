"""Anchored refinement from version 2.7 with cross-budget regularization."""
from .band19 import smooth
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import expit
import numpy as np

def objective(w,x,h,y,p,anchor,penalty=.08):
    # h and x are replays on the same training examples. No extra reads at inference.
    grad=np.zeros_like(w)
    val=0.
    for f in (x,h):
        s=f@w
        v,g=smooth(s,y,p,tau=.27,lo=.32,hi=.38,n=3)
        val+=.5*v+.2*np.mean(np.logaddexp(0,s)-y*s)
        grad+=f.T@(.5*g+.2*(expit(s)-y)/len(y))
    d=w-anchor
    gap=(x@d-h@d)
    val+=penalty*(d@d)+.12*np.mean(gap**2)
    grad+=2*penalty*d+.24*(x.T@gap-h.T@gap)/len(y)
    return val,grad

class Anchor:
    def transform(self,x,a,s):
        z=self.scale.transform(np.c_[x,a,s]).clip(-4,4)
        return np.c_[np.ones(len(z)),z]

    def fit(self,x,h,a,s,y,p):
        self.scale=StandardScaler().fit(np.c_[x,a,s])
        z=self.transform(x,a,s);t=self.transform(h,a,s)
        self.width=x.shape[1]+a.shape[1]
        def lr(f):return LogisticRegression(C=.018,max_iter=500).fit(f,y)
        self.prior=lr(z[:,1:1+self.width])
        self.direct=lr(z[:,1:])
        anchor=np.r_[self.prior.intercept_,self.prior.coef_[0],np.zeros(s.shape[1])]
        opt=minimize(objective,anchor,args=(z,t,y,p,anchor),method='L-BFGS-B',jac=True,options={'maxiter':140})
        if not opt.success:raise ArithmeticError(opt.message)
        self.w=opt.x
        return self

    def scores(self,x,a,s):
        t=self.transform(x,a,s)
        b=self.prior.decision_function(t[:,1:1+self.width])
        d=self.direct.decision_function(t[:,1:])
        r=t@self.w
        return dict(original=b,direct=d,anchor=r,blend=.5*(b+d),conservative=.65*b+.35*r,ensemble=.5*r+.5*d)
