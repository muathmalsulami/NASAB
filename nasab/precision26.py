"""Fit confidence using fixed candidate predictions. Group IDs only construct training pairs."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .band19 import smooth
from .rank18 import tree,lgb,PARAMS

def contrasts(group,y):
    ids=np.unique(group,return_inverse=True)[1]
    lookup=np.full(ids.max()+1,-1,int)
    lookup[ids[y]]=np.flatnonzero(y)
    if np.sum(lookup>=0)!=sum(y):raise ValueError('duplicate positives')
    neg=np.flatnonzero((~y)&(lookup[ids]>=0))
    return lookup[ids[neg]],neg

def objective(score,y,present,pairs,mix=.22):
    risk,grad=smooth(score,y,present,tau=.29,lo=.35,hi=.35,n=1)
    # Keep a proper loss outside the narrow operating region.
    risk+=.35*np.mean(np.logaddexp(0,score)-y*score)
    grad+=.35*(expit(score)-y)/len(y)
    a,b=pairs
    if mix and len(a):
        gap=score[b]-score[a]
        risk+=mix*np.mean(np.logaddexp(0,gap))
        dv=mix*expit(gap)/len(a)
        np.add.at(grad,b,dv);np.add.at(grad,a,-dv)
    return risk,grad

class Ranker:
    def fit(self,x,y,present,group):
        self.scale=StandardScaler().fit(x)
        z=self.scale.transform(x).clip(-4,4)
        self.lr=LogisticRegression(C=.018,max_iter=500).fit(z,y)
        self.tight=LogisticRegression(C=.004,max_iter=500).fit(z,y)
        self.loose=LogisticRegression(C=.06,max_iter=500).fit(z,y)
        self.adjacent=LogisticRegression(C=.012,max_iter=500).fit(z,y,sample_weight=np.where(present&~y,2.,1.))
        self.et=tree().fit(x,y)
        self.boost={}
        for name,params in [('gb',dict(objective='binary')),('lambda',dict(objective='lambdarank',lambdarank_truncation_level=int(.11*len(y))))]:
            data=lgb.Dataset(x,label=y.astype(int),group=[len(y)] if name=='lambda' else None)
            self.boost[name]=lgb.train(dict(PARAMS,**params),data,num_boost_round=95)
        pairs=contrasts(group,y)
        anchor=np.r_[self.lr.intercept_,self.lr.coef_[0]]
        xx=np.c_[np.ones(len(z)),z]
        self.beta={}
        for name,mix in [('target',0.),('paired',.22)]:
            def loss(w):
                risk,d=objective(xx@w,y,present,pairs,mix)
                delta=w-anchor
                return risk+.15*(delta@delta),xx.T@d+.3*delta
            res=minimize(loss,anchor,jac=True,method='L-BFGS-B',options={'maxiter':200})
            if not res.success:raise ArithmeticError(res.message)
            self.beta[name]=res.x
        return self

    def scores(self,x):
        z=self.scale.transform(x).clip(-4,4)
        s=dict(previous=x[:,0],joint=x[:,3],fusion=x[:,6],posterior=x[:,9],base=x[:,12],
               lr=self.lr.decision_function(z),et=logit(self.et.predict_proba(x)[:,1].clip(.001,.999)))
        for name,h in self.boost.items():s[name]=h.predict(x,raw_score=True,num_threads=1)
        for name,b in self.beta.items():s[name]=b[0]+z@b[1:]
        s['voting']=(s['lr']+s['et']+s['gb'])/3
        s['guard']=.55*s['previous']+.45*s['paired']
        s['blend']=.45*s['previous']+.3*s['paired']+.25*s['voting']
        for name in ['tight','loose','adjacent']:
            s[name]=getattr(self,name).decision_function(z)
        s['stable']=.5*s['lr']+.25*s['tight']+.25*s['paired']
        s['local']=.65*s['lr']+.35*s['paired']
        s['robust']=.5*s['tight']+.25*s['adjacent']+.25*s['gb']
        return s
