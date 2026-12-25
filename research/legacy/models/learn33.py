from exposure33 import *
from functools import lru_cache

def vector(x,aux,v):
    return np.c_[x[:,12:15],x[:,24:150],aux,v]

@lru_cache(None)
def fold(i):
    x,z,y,d,g=get31([i],'main')
    v,c=acquire(groups[i],i,.12,x[:,12])
    return vector(x,np.c_[x[:,203:352],z],v),y,d

def merge(ids):
    return tuple(map(np.concatenate,zip(*(fold(i) for i in ids))))

class Rank:
    def fit(self,ids,full=False):
        x,y,d=merge(ids)
        self.scale=StandardScaler().fit(x)
        t=self.scale.transform(x).clip(-4,4)
        self.models={}
        for n,k,reg in [('plain',-84,.012),('lr',None,.012),('tight',None,.002)]:
            self.models[n]=(k,LogisticRegression(C=reg,max_iter=500).fit(t[:,:k],y))
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(t,label=y.astype(int)),num_boost_round=95)
        self.full=full
        if full:
            self.et=tree().fit(t,y)
            self.lam=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=int(.11*len(y)/len(ids))),
                lgb.Dataset(t,label=y.astype(int),group=[len(fold(i)[1]) for i in ids]),num_boost_round=95)
        self.cond=[]
        for j in (2,3,4):
            idx=y|(d==j)|((d==1)&~y)
            self.cond.append(LogisticRegression(C=.005,max_iter=500).fit(t[idx],y[idx]))
        return self
    def scores(self,x):
        t=self.scale.transform(x).clip(-4,4)
        u={n:m.decision_function(t[:,:k]) for n,(k,m) in self.models.items()}
        u['gb']=self.gb.predict(t,num_threads=1,raw_score=True)
        if self.full:
            u['et']=self.et.predict_proba(t)[:,1]
            u['lambda']=self.lam.predict(t,num_threads=1,raw_score=True)
        u['cond']=-logsumexp([-m.decision_function(t) for m in self.cond],axis=0)
        u['mix']=.4*u['lr']+.3*u['cond']+.3*u['gb']
        u['lean']=.65*u['tight']+.35*u['gb']
        return u

def init():
    global groups
    groups=known()+[testrows()]
    for i,r in enumerate(groups):assert np.array_equal(panel(i)['commit'],[v['commit'] for v in r])

if __name__=='__main__':
    with threadpool_limits(1):
        init()
        a=defaultdict(list)
        for j in FOLDS:
            m=Rank().fit([i for i in FOLDS if i!=j])
            x,y,d=fold(j)
            for n,s in m.scores(x).items():a[n].append(match(y,s,d==1,.35)['error'])
        for n,v in a.items():print(n,np.round([np.mean(v),*v],4))
