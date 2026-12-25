from bench15 import methods,ablate,datasets,evaluate,write,load,R,np
from nasab.gap16 import fit_channel,features,elasticity
from nasab.posterior15 import target,weights,StandardScaler,LogisticRegression,make_pipeline,ExtraTreesClassifier,HistGradientBoostingClassifier,logit
from nasab.multi13 import fit_scores
from nasab.evolve14 import fit

def panels(which='design'):
    a,b,c=datasets()
    a+=load(R/'fresh15.json')
    if which!='design':
        old={r['repo'].split('/')[0].lower() for r in a+b+c}
        seen={h for r in a+b+c for h in r['digests']}
        t=load(R/(which+'16.json'))
        bad={r['repo'] for r in t if r['repo'].split('/')[0].lower() in old or seen.intersection(r['digests'])}
        c=[r for r in t if r['repo'] not in bad]
        print(which,'excluded',sorted(bad),flush=True)
    assert all(r['total']<=2097152 for r in c)
    return a,b,c

def baseline(a,b,c):
    m=methods(a,b,c)
    m['no_generator']=ablate(m)
    m['prior']=np.tile([.125]*4+[.5],(len(c),1))
    return m

def relative(r):
    d=np.asarray(r['distances'])
    x=d[0,1:]
    j=x.sum(axis=1).argmin()
    near=x[j]
    # Reference-specific edit scale, measured without chronological metadata.
    ref=np.sort((d[1:,1:].sum(axis=-1)+np.eye(4)*1e6),axis=1)[:,0]
    ctx=np.array([v['matches'] for v in r['context']]).reshape(-1,4)
    matches=ctx.sum(axis=0)
    changes=np.asarray(r['pairs'])[:,j]
    return np.r_[np.log1p(near.sum())-np.log1p(np.median(ref)),np.log1p(np.median(ref)),
        len(ctx),matches[j],matches.max(),matches.mean(),matches.max()-matches[j],
        np.sort(changes[:,5]-changes[:,13]),np.sort(changes[:,8]-changes[:,5]),
        np.sort(changes[:,10]),np.sort(changes[:,11]-changes[:,13])]

def augment(a,b,c,m):
    rows=b+c
    k=len(b)
    cond=m['combined'][:,:4]
    cond=cond/cond.sum(axis=1,keepdims=True)
    def dist(v):return np.column_stack([cond*(1-v[:,None]),v])
    signals=[]
    for mode in ('sites','context','both'):
        _,_,p=(fit if mode=='both' else fit_scores)(a,rows,mode)
        for name in ['extra','boost','pool']:signals.append(logit(np.clip(p[name][:,2],.001,.999)))
    z=np.column_stack(signals)
    rel=np.asarray([relative(r) for r in rows])
    w=weights(b)
    y=target(b)==4
    def head(x,C=.05):
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=1000))
        clf.fit(x[:k],y,logisticregression__sample_weight=w)
        return clf.predict_proba(x[k:])[:,1]
    params={v:fit_channel(a,v) for v in (True,False)}
    base=m['combined'][:,4]
    def blend(name,v):
        m[name]=dist(v)
        m[name+'_blend']=dist((base+v)/2)
    blend('relative',head(np.column_stack([z,rel])))
    for name,size,branch,depth in [('gap',True,True,3),('one',True,True,1),('flat',False,True,3),('chain',True,False,3)]:
        g,p=features(rows,params[size],size,branch,depth)
        if name=='gap':
            m['raw16']=p[k:]
            blend('channel',head(np.column_stack([z,g])))
        blend(name,head(np.column_stack([z,rel,g])))
    alpha=elasticity(a)
    print('size exponent',alpha,flush=True)
    pars=fit_channel(a,alpha)
    for name,branch,depth in [('adaptive',True,3),('adaptive_one',True,1),('adaptive_chain',False,3)]:
        g,_=features(rows,pars,alpha,branch,depth)
        blend(name,head(np.column_stack([z,rel,g])))
        if name=='adaptive':
            blend('shrink16',head(np.column_stack([z,rel,g]),.01))
            blend('dual16',head(np.column_stack([z,rel,g,features(rows,params[False],False)[0]])))
        else:
            blend(name.replace('adaptive','dual'),head(np.column_stack([z,rel,g,features(rows,params[False],False,branch,depth)[0]])))
    # Nonlinear controls receive the same measurements.
    g,_=features(rows,params[True])
    x=np.column_stack([z,rel,g])
    for name,clf in [('forest16',ExtraTreesClassifier(n_estimators=300,min_samples_leaf=12,random_state=16)),
                     ('boost16',HistGradientBoostingClassifier(max_iter=70,learning_rate=.05,max_leaf_nodes=6,l2_regularization=2,random_state=16,early_stopping=False))]:
        clf.fit(x[:k],y,sample_weight=w)
        blend(name,clf.predict_proba(x[k:])[:,1])
    return m

def predict(a,b,c):return augment(a,b,c,baseline(a,b,c))

if __name__=='__main__':
    a,b,c=panels()
    model=predict(a,b,c)
    rows=[dict(model=name,**evaluate(c,p)[0]) for name,p in model.items()]
    write('design16.csv',rows)
    for r in sorted(rows,key=lambda r:r['absent_brier'])[:20]:print(r['model'],*(round(r[k],6) for k in ('absent_brier','nll','loss')))
