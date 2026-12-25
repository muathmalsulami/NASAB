"""Second development pass. Use a same-query contrast only while fitting."""
from pilot14 import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
def paired(a,b,c,mode):
    def block(rows):
        ix,x,g=zip(*(evidence(blind(r),mode) for r in rows))
        return [r['ids'][j] for j,r in zip(ix,rows)],np.array(x),np.array(g)
    _,x,_=block(a)
    scaler=StandardScaler().fit(x)
    z=scaler.transform(x)
    assert all(l['commit']==r['commit'] and l['truth'] and not r['truth'] for l,r in zip(a[::2],a[1::2]))
    diff=z[::2]-z[1::2]
    linear=LogisticRegression(C=.02,fit_intercept=False,max_iter=1000).fit(
        np.vstack([diff,-diff]),np.repeat([1,0],len(diff)))
    ids,x,g=block(b+c)
    _,_,models=fit(a,b+c,mode)
    scores=np.column_stack([linear.decision_function(scaler.transform(x)),
        *[np.log(.001+safety(models[k])) for k in ('extra','boost','pool')]])
    k=len(b)
    y=[2 if r['truth'] is None else int(r['truth']!=i) for r,i in zip(b,ids)]
    probs=LogisticRegression(C=.3,max_iter=1000).fit(scores[:k],y).predict_proba(scores[k:])
    out=np.where(g[k:]>1e-10,safety(probs),0.)
    return ids[k:],out
def refinements(a,b,c,costs):
    for mode in ('base','ast','history','both','geometry'):
        pred,s=paired(a,b,c,mode)
        for cost in costs:
            accepted=s>cost
            stats,per=report(c,pred,accepted,cost)
            yield dict(model=mode+'_paired',cost=cost,threshold=cost,feasible='',**stats),per,pred,accepted,s
if __name__=='__main__':
    rows=[r for r,*_ in refinements(*split(evidence_rows('dev')),[5])]
    write('refine14.csv',rows)
    for r in rows:print(r['model'],r['loss'],r['issued'],r['wrong'],r['recall'])
