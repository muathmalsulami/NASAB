from clock37 import *
VAL=('36','36b','36c')
@lru_cache(None)
def fold37(t,rate=.12):
    rows=rows36(t)
    x,y,d=dataset35(t,rate)
    _,c=acquire(rows,t,rate,x[:,0])
    f=clock(rows,t,rate,x,c)
    aux=atomic(t,rows)
    return np.c_[x,aux,f],y,d

def merge37(tags,rate=.12):
    return tuple(map(np.concatenate,zip(*(fold37(t,rate) for t in tags))))

class ClockRank:
    def fit(self,tags,full=False):
        x,y,d=merge37(tags)
        self.scale=StandardScaler().fit(x)
        v=self.scale.transform(x).clip(-4,4)
        self.models={}
        for name,k in [('base',517),('clock',None),('simple',467)]:
            self.models[name]=k,LogisticRegression(C=.002,max_iter=500).fit(v[:,:k],y)
        for j in (2,3,4):
            idx=(d==1)|(d==j)
            self.models[str(j)]=None,LogisticRegression(C=.002,max_iter=500).fit(v[idx],y[idx])
        self.trees={}
        for k,name in [(467,'35gb'),(None,'gb')]:
            self.trees[name]=k,lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(v[:,:k],label=y.astype(int)),num_boost_round=115)
        self.full=full
        if full:
            self.et=tree().fit(v,y)
            self.lam=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=int(.11*len(y)/len(tags))),
                lgb.Dataset(v,label=y.astype(int),group=[len(fold37(t)[1]) for t in tags]),num_boost_round=115)
        return self
    def scores(self,x):
        v=self.scale.transform(x).clip(-4,4)
        u={n:m.decision_function(v[:,:k]) for n,(k,m) in self.models.items()}
        u.update({n:m.predict(v[:,:k],num_threads=1,raw_score=True) for n,(k,m) in self.trees.items()})
        u['conditional']=-logsumexp([-u[str(j)] for j in (2,3,4)],axis=0)
        u['ensemble']=.55*u['clock']+.25*u['conditional']+.2*u['gb']
        if self.full:
            u['et']=self.et.predict_proba(v)[:,1]
            u['lambda']=self.lam.predict(v,num_threads=1,raw_score=True)
        return u

def dev(tags):
    x,y,d=merge37(VAL)
    s=ClockRank().fit(tags).scores(x)
    sizes=[len(rows36(t)) for t in VAL]
    for n,v in s.items():
        ix=np.argsort(-v)
        sel=ix[:1+np.argmax(np.cumsum(y[ix])>=.35*sum(d==1))]
        print(n,np.round([match(y[i],v[i],d[i]==1,.35)['error'] for i in [slice(None),*np.split(np.arange(len(y)),np.cumsum(sizes)[:-1])]],4),sum(d[sel]==2),flush=True)
if __name__=='__main__':
    learn33.init()
    with threadpool_limits(1):
        dev(TRAIN)
        dev(TRAIN+DEV+TESTDEV)
