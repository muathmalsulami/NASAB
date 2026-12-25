import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from .rank18 import tree,lgb,PARAMS

def enrich(x,a):
    # Probe features end with overall(6), active(6), matches(5), interactions(6).
    total,active=np.expm1(x[:,[-23,-17]]).T
    miss=np.expm1(x[:,-22])
    z=x[:,[0,3,6,9,15,18,21]]
    prior=x[:,12]
    diff=z-prior[:,None]
    reliability=np.c_[total==0,1/(1+total),active/(1+total),miss/(1+total)]
    return np.c_[x,a,diff,z.std(1),np.ptp(z,axis=1),reliability,
                 (reliability[:,:,None]*np.c_[prior,diff[:,0],diff[:,3],z.std(1)][:,None,:]).reshape(len(x),-1)]

class BudgetRank:
    def fit(self,x,aux,y,groups):
        base=np.c_[x,aux]
        u=enrich(x,aux)
        self.base=StandardScaler().fit(base)
        self.z=StandardScaler().fit(u)
        t=self.z.transform(u).clip(-4,4)
        _,idx,num=np.unique(groups,return_inverse=True,return_counts=True)
        w=1/np.sqrt(num[idx]);w/=w.mean()
        def lr(X,W=None,c=.018):
            return LogisticRegression(C=c,max_iter=500).fit(X,y,sample_weight=W)
        self.plain=lr(self.base.transform(base).clip(-4,4))
        self.rich=lr(t)
        self.balanced=lr(t,w,.008)
        self.et=tree().fit(u,y)
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(u,label=y.astype(int)),num_boost_round=95)
        return self
    def scores(self,x,aux):
        u=enrich(x,aux)
        t=self.z.transform(u).clip(-4,4)
        p=self.plain.decision_function(self.base.transform(np.c_[x,aux]).clip(-4,4))
        a=self.rich.decision_function(t)
        b=self.balanced.decision_function(t)
        e=logit(self.et.predict_proba(u)[:,1].clip(.001,.999))
        g=self.gb.predict(u,raw_score=True,num_threads=1)
        return dict(matched=p,rich=a,balanced=b,extra=e,boost=g,
                    vote=(p+e+g)/3,robust=.5*b+.25*g+.25*e,
                    median=np.median([p,a,b,g,e],axis=0),soft=.5*a+.25*b+.25*g)

def calibrated_cut(score,good,present,owners,alpha=.1,draws=2000):
    # Lower quantile of cluster-resampled thresholds. No IID coverage claim.
    if not 0<alpha<1 or not np.isfinite(score).all():raise ValueError('invalid inputs')
    ids=np.unique(owners,return_inverse=True)[1]
    n=ids.max()+1
    weights=np.random.default_rng(28).multinomial(n,np.full(n,1/n),draws)
    target=np.ceil(.35*(weights@np.bincount(ids,weights=present,minlength=n)))
    positive=np.flatnonzero(good)
    order=positive[np.argsort(-score[positive])]
    counts=np.cumsum(weights[:,ids[order]],axis=1)
    if not len(order) or (target<=0).any() or (counts[:,-1]<target).any():
        raise ValueError('insufficient calibration support')
    cuts=score[order[np.argmax(counts>=target[:,None],axis=1)]]
    return float(np.quantile(cuts,alpha,method='lower'))
