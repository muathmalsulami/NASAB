from size30 import *
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from scipy.special import expit

def material(ids,mode):
    x,h,a,b,y,p=design29(ids)
    f,t=[np.concatenate([np.load(R/f'{prefix}{j}.npy') for j in ids]) for prefix in ('frag30_',f'bytes30_{mode}_')]
    return (h if mode=='half' else x),a,b,f,t,y,np.concatenate([panel(j)['depth'] for j in ids])

class Fragment:
    def fit(self,ids=FOLDS):
        x,a,b,f,t,y,d=material(ids,'main')
        self.scale=StandardScaler().fit(np.c_[x,a,b,f,t])
        self.widths=np.cumsum([x.shape[1]+a.shape[1],b.shape[1],f.shape[1],t.shape[1]])
        z=self.scale.transform(np.c_[x,a,b,f,t]).clip(-4,4)
        self.models={}
        for name,k in zip(('base','sync','scope','all'),self.widths):
            self.models[name]=LogisticRegression(C=.018,max_iter=500).fit(z[:,:k],y)
        # Add a regularized correction to 2.7 learned on direct vs skipped parents.
        anchor=self.models['base'].decision_function(z[:,:self.widths[0]])
        w=z[:,self.widths[0]:]
        keep=y|(d==2)
        def fn(beta):
            pred=anchor+w@beta
            prob=expit(pred)
            mult=1.+keep*2
            return np.sum(mult*(np.logaddexp(0,pred)-pred*y))+60*(beta@beta),w.T@(mult*(prob-y))+120*beta
        opt=minimize(fn,np.zeros(w.shape[1]),method='L-BFGS-B',jac=True)
        if not opt.success:raise ArithmeticError(opt.message)
        self.beta=opt.x
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(z,label=y.astype(int)),num_boost_round=95)
        return self
    def scores(self,x,a,b,f,t):
        z=self.scale.transform(np.c_[x,a,b,f,t]).clip(-4,4)
        out={n:v.decision_function(z[:,:k]) for (n,v),k in zip(self.models.items(),self.widths)}
        out['correction']=out['base']+z[:,self.widths[0]:]@self.beta
        out['gb']=self.gb.predict(z,raw_score=True,num_threads=1)
        out['mix']=.5*out['all']+.25*out['correction']+.25*out['gb']
        out['shrink']=.5*out['base']+.5*out['all']
        return out
def dev():
    stats=[]
    for j in FOLDS:
        learner=Fragment().fit([i for i in FOLDS if i!=j])
        for mode in ('main','half'):
            x,a,b,f,t,y,d=material([j],mode)
            pred=learner.scores(x,a,b,f,t)
            for n,s in pred.items():
                stats.append(dict(fold=j,name=n,mode=mode,error=match(y,s,d==1,.35)['error'],
                           near=match(y,s,d==1,.35,d<=2)['error'],band=area(y,s,d==1)))
    write('dev30.csv',stats)
    for n in pred:
        print(n,np.round([np.mean([r[k] for r in stats if r['name']==n and r['mode']==mode]) for k in ['error','near','band'] for mode in ['main','half']],5))
if __name__=='__main__':
    with threadpool_limits(1):dev()
