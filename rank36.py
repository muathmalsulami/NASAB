from atomic36 import *
from scipy.special import expit
TESTDEV=('35','35b','35c')

@lru_cache(None)
def rows36(t):
    return learn33.groups[t] if isinstance(t,int) else hold30(t)

def atomic(t,r):
    with np.load(R/f'atomic36_{t}.npz') as saved:
        assert saved['digest'].tolist()==[sha(str(row['digests']).encode()) for row in r]
        return saved['x']

def get36(tags,rate=.12):
    x,y,d=merge35(tags,rate)
    f=np.concatenate([atomic(t,rows36(t)) for t in tags])
    return np.c_[x,f],y,d

def indices(tags):
    groups=defaultdict(dict);i=0
    for t in tags:
        for r in rows36(t):
            groups[(r['repo'],r['commit'])][r['steps']]=i;i+=1
    out=np.array([[g[j] for j in range(1,5)] for g in groups.values()])
    assert sorted(out.ravel())==list(range(i))
    return out

class Model:
    def fit(self,tags,controls=False):
        a,y,d=get36(tags)
        self.scale=StandardScaler().fit(a)
        x=self.scale.transform(a).clip(-4,4)
        def train(t,lab,w=None,rounds=115):
            return lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(t,label=lab.astype(int),weight=w),num_boost_round=rounds)
        self.gb=train(x[:,:467],y)
        self.atomic=train(x,y)
        self.near=train(x[d<=2],y[d<=2])
        self.gate=train(x,d<=2)
        self.hard=train(x,y,1+2.*(d==2))
        self.lr=LogisticRegression(C=.002,max_iter=500).fit(x,y)
        p=indices(tags)
        p=p[y[p[:,0]]]
        gap=x[p[:,0]]-x[p[:,1]]
        self.contrast=LogisticRegression(fit_intercept=False,C=.001,max_iter=500).fit(np.vstack([gap,-gap]),np.repeat([1,0],len(gap)))
        self.controls=controls
        if controls:
            self.et=tree().fit(x,y)
            self.lam=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=int(.11*len(y)/len(tags))),
                lgb.Dataset(x,label=y.astype(int),group=[len(dataset35(i)[1]) for i in tags]),num_boost_round=115)
        return self
    def scores(self,a):
        x=self.scale.transform(a).clip(-4,4)
        def score(model,v=x):return model.predict(v,num_threads=1,raw_score=True)
        u={'35gb':score(self.gb,x[:,:467]),'atomic':score(self.atomic),'heavy':score(self.hard),
           'lr':self.lr.decision_function(x),'pair':self.contrast.decision_function(x)}
        pn=expit(score(self.near))*expit(score(self.gate))
        u['split']=np.log(pn/(1-pn))
        u['two']=.4*u['35gb']+.3*u['split']+.3*u['atomic']
        u['paired']=.8*u['two']+.2*u['pair']
        u['mix']=.5*u['two']+.25*u['lr']+.25*u['heavy']
        if self.controls:
            u['et']=self.et.predict_proba(x)[:,1]
            u['lambda']=score(self.lam)
        return u

def dev():
    learn33.init()
    m=Model().fit(TRAIN)
    x,y,d=get36(TESTDEV)
    scores=m.scores(x)
    prev=np.concatenate([np.load(R/f'rank{t}_main.npz')['gb'] for t in TESTDEV])
    np.testing.assert_allclose(scores['35gb'],prev,atol=1e-7)
    def accepted(s):
        order=np.argsort(-s)
        end=np.argmax(np.cumsum(y[order])>=.35*sum(d==1))
        used=np.zeros(len(d),bool);used[order[:end+1]]=True
        return used
    wrong=accepted(prev)&(d==2)
    assert wrong.sum()==58
    for n,s in scores.items():
        a=accepted(s)
        print(n,round(match(y,s,d==1,.35)['error'],5),sum(a&wrong),sum(a&(d==2)&~wrong),sum(a&~y))
if __name__=='__main__':
    with threadpool_limits(1):dev()
