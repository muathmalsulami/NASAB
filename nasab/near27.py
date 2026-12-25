import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .precision26 import contrasts

class Near:
    def fit(self,x,aux,y,depth,group):
        self.base=StandardScaler().fit(x)
        self.style=StandardScaler().fit(aux)
        z=self.base.transform(x).clip(-4,4)
        t=np.c_[z,self.style.transform(aux).clip(-4,4)]
        keep=(depth==2)|y
        i,j=contrasts(group,y)
        pair=depth[j]==2
        diff=t[i[pair]]-t[j[pair]]
        self.rank=LogisticRegression(C=.004,fit_intercept=False,max_iter=500).fit(
            np.vstack([diff,-diff]),np.repeat([1,0],len(diff)))
        def model(X,Y,weight=None):
            return LogisticRegression(C=.018,max_iter=500).fit(X,Y,sample_weight=weight)
        self.base_lr=model(z,y)
        self.full=model(t,y)
        self.bare=model(z[keep],y[keep])
        self.near=model(t[keep],y[keep])
        self.weighted=model(t,y,np.where(depth==2,2.,1.))
        self.multi=model(t,np.where(y,0,depth))
        return self
    def scores(self,x,aux):
        z=self.base.transform(x).clip(-4,4)
        t=np.c_[z,self.style.transform(aux).clip(-4,4)]
        base=self.base_lr.decision_function(z)
        full=self.full.decision_function(t)
        near=self.near.decision_function(t)
        bare=self.bare.decision_function(z)
        rank=self.rank.decision_function(t)
        logits=self.multi.decision_function(t)
        joint=logits[:,0]-logsumexp(logits[:,1:],axis=1)
        return dict(refit=base,motif=full,bare=bare,near=near,weighted=self.weighted.decision_function(t),
                    decomposition=joint,contrast=rank,local=.7*full+.3*near,hybrid=.5*full+.25*near+.25*rank,
                    plain=.7*base+.3*bare,mixture=.5*joint+.5*full)
