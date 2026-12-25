"""Numeric-only interface. The only chronological input is an anonymous past summary."""
from .multi13 import features, safety, choose
import numpy as np
from itertools import permutations
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from collections import Counter

def blind(row):
    fields=('pairs','graphs','joint','structure','past')
    clean={key:row[key] for key in fields}
    clean['context']=[{'matches':t['matches']} for t in row['context']]
    return clean

def evidence(row,mode):
    i,x,gap=features(row,'context')
    if mode=='base':return i,x,gap
    a=np.asarray(row['structure'])
    # Compare candidate edits with runner-up and median of alternatives.
    raw=np.array(row['pairs'])[:,:,[0,1,2,4]].sum(axis=(0,2))
    order=np.argsort(raw,kind='stable')
    near=order[1]
    ast=np.r_[a[i],a[near]-a[i],np.mean(a,axis=0)-a[i]]
    past=np.array(row['past'])
    if mode=='ast':return i,np.r_[x,ast],gap
    if mode=='history':return i,np.r_[x,past],gap
    if mode=='both':return i,np.r_[x,ast,past],gap
    # Infer candidate geometry from the unordered pair only. Direction is never supplied.
    g=np.asarray(row['graphs'])
    dist=g.sum(axis=0)
    lengths=[]
    for path in permutations(range(4)):
        length=sum(dist[j,k] for j,k in zip(path,path[1:]))
        lengths.append((length,i in (path[0],path[-1])))
    lo=min(l for l,v in lengths if v)
    mid=min(l for l,v in lengths if not v)
    ds=dist[np.triu_indices(4,1)]
    typical=np.median(ds)
    scale=np.maximum(1e-6,typical)
    shape=[lo/scale,mid/scale,(mid-lo)/scale,raw[i]/scale,raw[near]/scale,
           np.mean(ds),np.mean(np.sum(g==0,axis=0)[np.triu_indices(4,1)]),
           np.mean(ds<raw[i]/4),np.mean(dist[i]>raw[i]/4)]
    # Prefer interpretable compact measurements over all interaction terms.
    return i,np.r_[x[:22],x[-8:],ast[:22],ast[22:32],past,shape],gap

def fit(train,evals,mode):
    def matrix(rows):
        i,x,gap=zip(*(evidence(blind(r),mode) for r in rows))
        return [r['ids'][j] for j,r in zip(i,rows)],np.array(x),np.array(gap)
    ids,x,_=matrix(train)
    y=np.array([2 if r['truth'] is None else int(i!=r['truth']) for r,i in zip(train,ids)])
    counts=Counter(r['repo'] for r in train)
    w=np.array([1/counts[r['repo']] for r in train])
    selected,z,gap=matrix(evals)
    out={}
    for name,model in [
        ('extra',ExtraTreesClassifier(n_estimators=240,min_samples_leaf=4,random_state=13,n_jobs=1)),
        ('boost',HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=65,learning_rate=.06,l2_regularization=2,
             min_samples_leaf=14,early_stopping=False,random_state=13)),
        ('logit',make_pipeline(StandardScaler(),LogisticRegression(C=.09,max_iter=1200)))]:
        model.fit(x,y,**{'logisticregression__sample_weight' if name=='logit' else 'sample_weight':w/w.mean()})
        out[name]=model.predict_proba(z)
    out['pool']=np.mean(list(out.values()),axis=0)
    return selected,gap,out
