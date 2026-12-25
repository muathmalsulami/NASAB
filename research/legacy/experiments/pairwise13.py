"""Fit a contrast between the same training query with/without its parent, never at inference."""
from cycle13 import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def contrast(train,cal,test,mode):
    def block(data):
        ix,x,gap=zip(*(features(r,mode) for r in data))
        return [r['ids'][i] for i,r in zip(ix,data)],np.array(x),np.array(gap)
    ids,x,_=block(train)
    scale=StandardScaler().fit(x)
    for r,t in zip(train[::2],train[1::2]):
        if r['commit']!=t['commit'] or r['truth'] is None or t['truth'] is not None:raise ValueError('pair')
    z=scale.transform(x)
    dx=z[::2]-z[1::2]
    model=LogisticRegression(C=.02,fit_intercept=False).fit(np.vstack([dx,-dx]),np.repeat([1,0],len(dx)))
    ii,xx,gap=block(cal+test)
    _,_,P=fit_scores(train,cal+test,mode)
    pooled=P['pool']
    h=np.column_stack([model.decision_function(scale.transform(xx)),np.log(safety(pooled)+.001),
        np.log(safety(P['extra'])+.001),np.log(safety(P['boost'])+.001)])
    k=len(cal)
    y=[2 if r['truth'] is None else int(r['truth']!=i) for r,i in zip(cal,ii)]
    est=LogisticRegression(C=.3,max_iter=1000).fit(h[:k],y)
    p=est.predict_proba(h[k:])
    return ii[k:],np.where(gap[k:]>1e-10,safety(p),0.)

if __name__=='__main__':
    a,b,c=split(dataset('dev'))
    table=[]
    for m in ['mean','joint','context','sites_full']:
        ii,s=contrast(a,b,c,m)
        for cost in [2,5,10]:
            stats,_=report(c,ii,s>cost,cost)
            table.append(dict(mode=m,cost=cost,**stats))
            if cost==5:print(m,stats)
    write('pairedDev13.csv',table)
