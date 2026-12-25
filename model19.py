from data19 import folds,owner
from model18 import np,labels,design,weights,LogisticRegression,expit,logit,write,anonymous
from nasab.multi13 import fit_scores,features
from nasab.evolve14 import fit
from nasab.band19 import area,optimize,smooth
from metrics17 import match
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from nasab.rank18 import lgb,PARAMS

def candidate(r):
    return r['ids'][features(r,'mean')[0]]

def matrix(a,rows):
    # Every base learner uses the same content-only reference rule.
    ids=[candidate(r) for r in rows]
    cols=[]
    for mode in ('both','ast','sites_full','context'):
        got,_,models=(fit if mode in ('both','ast') else fit_scores)(a,rows,mode)
        assert got==ids
        for name in ['boost','logit','extra']:
            cols.append(logit(np.clip(models[name][:,0],.002,.998)))
    return np.column_stack(cols)

def boost_band(a,rows):
    keys,x=design(a)
    y,known=labels(a,keys)
    _,z=design(rows)
    def obj(raw,ds):
        loss,g=smooth(raw,y,known,.85,n=5)
        # Constant positive curvature proxy for first-order boosting.
        return len(y)*g,np.full(len(y),.35)
    params=dict(PARAMS,objective=obj,learning_rate=.04)
    clf=lgb.train(params,lgb.Dataset(x,label=y.astype(int)),num_boost_round=65)
    return clf.predict(z,raw_score=True,num_threads=1)

def score19(a,b,c):
    rows=b+c
    k=len(b)
    ids=list(map(candidate,rows))
    y,present=labels(b,ids[:k])
    z=matrix(a,rows)
    scale=StandardScaler().fit(z[:k])
    z=np.clip(scale.transform(z),-5,5)
    x=z[:k]
    prior=np.ones(x.shape[1])/x.shape[1]
    out={'mean19':z@prior,'boost_band19':boost_band(a,rows)}
    for name,reg,tau in [('direct19',.06,.35),('cold19',.06,.15),('ridge19',.4,.35)]:
        out[name]=z@optimize(x,y,present,prior,reg,tau)
    logistic=LogisticRegression(C=.1,max_iter=600).fit(x,y)
    out['logistic19']=logistic.decision_function(z)
    pos=x[y];neg=x[~y]
    def pair(beta):
        d=(neg@beta)[:,None]-(pos@beta)[None,:]
        u=expit(d)
        return np.logaddexp(0,d).mean()+.03*np.sum((beta-prior)**2),(
            neg.T@u.sum(axis=1)-pos.T@u.sum(axis=0))/d.size+.06*(beta-prior)
    out['pair19']=z@minimize(pair,prior,jac=True,method='L-BFGS-B').x
    return out,z,ids,y,present

def calibrate(scores,y,present,k):
    for name,s in scores.items():
        def prob(t):
            model=LogisticRegression(C=.4,max_iter=500).fit(s[:k,None],t)
            return expit(model.intercept_[0]+max(0,model.coef_[0,0])*s[k:])
        good=prob(y)
        yield name,(s[k:],good,np.maximum(good,prob(present)))

def pilot(job):
    i,a,b,c,step=job
    raw,z,ids,y,present=score19(a,b,[anonymous(r) for r in c])
    if step:
        from refine19 import improve
        improve(raw,z,y,present,b)
    good,possible=labels(c,list(map(candidate,c)))
    return [dict(fold=i,model=m,area=area(good,s[len(b):],possible),
        err35=match(good,s[len(b):],possible,.35)['error']) for m,s in raw.items()]

def dev(step=False):
    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(3) as pool:
        table=[r for part in pool.map(pilot,[(i,*f,step) for i,f in enumerate(folds())]) for r in part]
    write('refined19.csv' if step else 'pilot19.csv',table)
    for m in dict.fromkeys(z['model'] for z in table):
        vs=[z['area'] for z in table if z['model']==m]
        print(m,np.round(vs,4),round(np.mean(vs),6))
if __name__=='__main__':dev()
