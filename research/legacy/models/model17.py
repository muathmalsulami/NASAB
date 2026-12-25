"""Predict whether the parent is absent using auxiliary labels at training only."""
from model16 import *
from nasab.evolve14 import evidence,blind
from nasab.multi13 import features as sites
from nasab.posterior15 import observable
from metrics17 import scores,labels,match
from fetch09 import sha
from sklearn.ensemble import HistGradientBoostingRegressor

def owner(r):return r['repo'].split('/')[0].lower()
def groups(test=False):
    prior=load(R/'prior17.json')
    owners=sorted({owner(r) for r in prior},key=lambda x:sha(('fold17/'+x).encode()))
    n=len(owners)//5
    pieces=[owners[2*n:],owners[n:2*n],owners[:n]]
    unseen=set()
    out=[]
    if test:
        fresh=load(R/'fresh17.json')
        assert not set(owners)&{owner(r) for r in fresh}
        pieces.append(sorted({owner(r) for r in fresh}))
    for j,names in enumerate(pieces):
        rows=[r for r in (prior if j<3 else fresh) if owner(r) in names]
        bad={owner(r) for r in rows if unseen.intersection(r['digests'])}
        if bad:print('excluded overlap',sorted(bad))
        rows=[r for r in rows if owner(r) not in bad]
        unseen.update(h for r in rows for h in r['digests'])
        assert max(r['total'] for r in rows)<=2097152
        out.append(rows)
    return out[0],out[1],out[-1]

def compact(row):
    i,x,_=evidence(blind(row),'both')
    g=np.array(row['graphs'])
    d=np.array(row['distances'])
    a=np.array(row['pairs'])
    best=a[:,:,[0,1,2,4]].sum(axis=2)
    order=best.sum(axis=0).argsort(kind='stable')
    # Shared versus conflicting nearest neighbours across the two files.
    delta=d[0,1:,:]
    tri=np.abs(delta[:,None]-delta[None,:])
    shared=(delta[:,None]+delta[None,:]-d[1:,1:])/2
    ratio=shared/(1+np.minimum(delta[:,None],delta[None,:]))
    idx=np.delete(order,np.where(order==i))
    return np.r_[x,relative(row),np.sort(best[:,i]-best.min(axis=1)),
        np.sort(delta[i]/(1+np.median(delta,axis=0))),np.sort(ratio[i,idx].ravel()),
        np.sort((tri[i,idx]/(1+d[1+i,1:][idx])).ravel()),
        np.sort((g[:,i,idx]==0).sum(axis=1)),np.sort(g[:,i,idx].mean(axis=1))]

def train17(a,b,c,base):
    rows=b+c
    x=np.array([compact(r) for r in a])
    z=np.array([compact(r) for r in rows])
    t=target(a)
    w=weights(a)
    k=len(b)
    y=target(b)==4
    freq=weights(b)
    p=base['combined'][:,:4]
    rank=p/p.sum(axis=1,keepdims=True)
    def mass(v):return np.column_stack([rank*(1-v[:,None]),v])
    def calibrate(columns,C=.08):
        xx=np.column_stack(columns)
        est=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1500))
        est.fit(xx[:k],y,logisticregression__sample_weight=freq)
        return est.predict_proba(xx[k:])[:,1]
    def fitbinary(model,mask):
        model.fit(x,mask,sample_weight=w)
        return model.predict_proba(z)[:,1]
    def tree():return ExtraTreesClassifier(n_estimators=220,min_samples_leaf=5,random_state=17)
    def boost():return HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=7,learning_rate=.055,
                         min_samples_leaf=14,l2_regularization=2,early_stopping=False,random_state=17)
    def lp(p):return logit(np.clip(p,.002,.998))
    direct=[lp(fitbinary(clf,t==4)) for clf in (tree(),boost())]
    lin=make_pipeline(StandardScaler(),LogisticRegression(C=.04,max_iter=1500))
    lin.fit(x,t==4,logisticregression__sample_weight=w)
    direct.append(lp(lin.predict_proba(z)[:,1]))
    # Auxiliary gap and topology labels, never metadata from a new query.
    gap=np.array([r['gap'] if r['truth'] is None else 0 for r in a])
    side=np.array([bool(r['side']) for r in a])
    ordinal=[lp(fitbinary(boost(),gap>=j)) for j in (2,3)]
    branch=lp(fitbinary(tree(),side))
    arm=lp(fitbinary(boost(),(t==4)&side))
    scale=StandardScaler().fit(x)
    dx=scale.transform(x)[1::2]-scale.transform(x)[::2]
    contrast=LogisticRegression(C=.015,fit_intercept=False,max_iter=1000).fit(
        np.vstack([dx,-dx]),np.repeat([1,0],len(dx))).decision_function(scale.transform(z))
    from lightgbm import LGBMClassifier
    lgb=LGBMClassifier(n_estimators=100,num_leaves=9,learning_rate=.05,reg_lambda=2,n_jobs=1,
                       deterministic=True,force_col_wise=True,random_state=17,verbosity=-1)
    lp_light=lp(fitbinary(lgb,t==4))
    base['lightgbm']=mass(calibrate([lp_light]))
    base['extra17']=mass(calibrate([direct[0]]))
    base['boost17']=mass(calibrate([direct[1]]))
    core=direct+[contrast]
    extra=[branch,arm,branch*(direct[0]+direct[1])/2]
    for name,cols in [('binary17',direct),('paired17',core),('gap17',core+ordinal),
                      ('light_joint17',core+extra+ordinal+[lp_light]),('fork17',core+extra),('joint17',core+ordinal+extra)]:
        v=calibrate(cols)
        base[name]=mass(v)
        base[name+'_mix']=mass(.5*(base['dual16'][:,4]+v))
    return base

def predict17(a,b,c):
    return train17(a,b,c,predict(a,b,c))

def development(a,b,c,m):
    table=[]
    for name,p in m.items():
        ids,s=scores(c,p)
        good,present=labels(c,ids)
        result=evaluate(c,p)[0]
        table.append(dict(model=name,**result,**{'err'+str(k):(match(good,s,present,k/100) or {'error':float('nan')})['error'] for k in (20,35,50)}))
    return table

if __name__=='__main__':
    a,b,c=groups()
    for g in a,b,c:print(len({owner(r) for r in g}),len(g),sum(bool(r['side']) for r in g),sum(r['parallel'] for r in g),flush=True)
    table=development(a,b,c,predict17(a,b,c))
    write('design17.csv',table)
    for i,r in enumerate(sorted(table,key=lambda z:z['err35'])):
        if i<4 or '17' in r['model']:print(r['model'],*(round(r[k],5) for k in ('err20','err35','err50','absent_brier','loss')))
