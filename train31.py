from prepare31 import *
from scipy.special import logsumexp,softmax
from nasab.band19 import smooth
from sklearn.preprocessing import StandardScaler

def get31(ids,mode):
    x,a,b,f,t,y,d=material(ids,mode)
    z=np.concatenate([np.load(R/f'scale31_{i}.npy') for i in ids])
    group=np.concatenate([np.full(len(panel(i)['main']),k) for k,i in enumerate(ids)])
    return np.c_[x,a,b,f,t],z,y,d,group

def features31(x,z):
    # Width of a typical edit relative to the same anonymous panel.
    r=z[:,36:40]
    h=x[:,[0,3,9,12]]
    return np.c_[x,z,(h[:,:,None]*r[:,None,:]).reshape(len(x),-1)]

def robust(w,x,y,p,env,prior,center):
    score=x@w+prior
    n=np.bincount(env)
    err=np.logaddexp(0,score)-score*y
    losses=np.bincount(env,weights=err)/n
    mass=softmax(20.*losses)
    value=.4*logsumexp(20.*losses)/20.
    grad=.4*(expit(score)-y)*mass[env]/n[env]
    risk,slope=smooth(score,y,p,lo=.33,hi=.37,tau=.28,n=3)
    delta=w-center
    return value+risk+.15*(delta@delta),x.T@(grad+slope)+.30*delta

class ScaleRank:
    def fit(self,ids=FOLDS):
        x,z,y,d,g=get31(ids,'main')
        self.base=Fragment().fit(ids)
        v=features31(x,z)
        self.scale=StandardScaler().fit(v)
        t=self.scale.transform(v).clip(-4,4)
        self.lr=LogisticRegression(C=.012,max_iter=500).fit(t,y)
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(t,label=y.astype(int)),num_boost_round=95)
        self.width=x.shape[1]
        anchor=self.base.models['all']
        prior=anchor.decision_function(t[:,:self.width])
        center=np.zeros(t.shape[1])
        res=minimize(robust,center,args=(t,y,d==1,g,prior,center),method='L-BFGS-B',jac=True)
        if not res.success:raise ArithmeticError(res.message)
        self.w=res.x
        return self
    def scores(self,x,z):
        t=self.scale.transform(features31(x,z)).clip(-4,4)
        old=t[:,:self.width]
        pred={n:h.decision_function(old[:,:k]) for (n,h),k in zip(self.base.models.items(),self.base.widths)}
        base=.5*pred['all']+.25*(pred['base']+old[:,self.base.widths[0]:]@self.base.beta)+.25*self.base.gb.predict(old,raw_score=True,num_threads=1)
        lr=self.lr.decision_function(t)
        gb=self.gb.predict(t,raw_score=True,num_threads=1)
        guard=pred['all']+t@self.w
        return dict(previous=base,lr=lr,gb=gb,guard=guard,
                    mean=(lr+gb+guard)/3,blend=.5*base+.25*(guard+lr),
                    stable=.5*guard+.3*base+.2*gb,median=np.median([base,lr,gb,guard],axis=0))

def dev():
    stats=[]
    for j in FOLDS:
        model=ScaleRank().fit([i for i in FOLDS if i!=j])
        for mode in ('main','half'):
            x,z,y,d,g=get31([j],mode)
            pred=model.scores(x,z)
            for n,s in pred.items():
                stats.append(dict(fold=j,name=n,mode=mode,error=match(y,s,d==1,.35)['error'],
                           near=match(y,s,d==1,.35,d<=2)['error'],band=area(y,s,d==1)))
        print(j,flush=True)
    write('dev31.csv',stats)
    for n in pred:
        a=np.array([r['error'] for r in stats if r['name']==n])
        print(n,np.round([*a.reshape(-1,2).mean(0),a.max(),a.mean()+.25*a.max()],5))
if __name__=='__main__':
    with threadpool_limits(1):dev()
