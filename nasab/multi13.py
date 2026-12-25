"""Two-file selective attribution from simultaneous edits."""
import numpy as np
from .risk12 import rank
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def features(r,mode):
    a=np.asarray(r['pairs'])
    g=np.asarray(r['graphs'])
    if mode=='single':
        i,x=rank(a[0],g[0],'mix')
        return i,x,x[2]
    p=a.mean(axis=0)
    graph=g.mean(axis=0)
    i,x=rank(p,graph,'mix')
    if mode=='mean':return i,x,x[2]
    ctx=None
    if mode.startswith('context'):
        match=np.zeros(4)
        for t in r['context']:match+=np.array(t['matches'])
        raw=a[:,:,[0,1,2,4]].sum(axis=(0,2))
        order=np.argsort(raw,kind='stable')
        ctx=np.r_[len(r['context']),match[order],match.max()-match[i],sum(match>0),sum(match==match[i])]
        if mode=='context_mean':return i,np.r_[x,ctx],x[2]
    # For each rival measure the share of the separating distance explained
    # on each path. Min/max summaries keep the result invariant to path order.
    dist=a[:,:,[0,1,2,4]].sum(axis=2)
    rows=[]
    for j in range(4):
        if j==i:continue
        sep=g[:,i,j]
        diff=dist[:,j]-dist[:,i]
        relative=diff/(.0001+sep*4)
        signal=np.where(sep>0,diff/(dist[:,i]+dist[:,j]+.0001),0)
        rows.append([sep.sum(),min(sep),max(sep),sum(sep>0),
            sum(diff),min(relative),max(relative),min(signal),max(signal),
            sum(diff<0),sum(diff>0),min(a[:,j,7]-a[:,i,7]),max(a[:,j,7]-a[:,i,7])])
    rows=np.array(rows)
    selected=a[:,i,:]
    evidence=np.r_[x,selected.min(axis=0),selected.max(axis=0),rows.min(axis=0),
            rows.mean(axis=0),rows[rows[:,4].argmin()],(dist==dist.min(axis=1,keepdims=True)).sum()]
    if mode in ('joint','sites','sites_full','context'):
        joint=np.asarray(r['joint'])
        evidence=np.r_[evidence,joint[i],joint[i]-np.delete(joint,i,axis=0).mean(axis=0),
                       joint[i]-np.delete(joint,i,axis=0).max(axis=0)]
    if mode in ('sites','sites_full'):
        patches=np.asarray(r['edits'])
        base=patches[i]
        rest=np.delete(patches,i,axis=0)
        simple=np.r_[base,base-rest.min(axis=0),x[:7],joint[i]]
        evidence=np.r_[evidence,simple] if mode=='sites_full' else simple
    if ctx is not None:evidence=np.r_[evidence,ctx]
    return i,evidence,x[2]

def fit_scores(train,evals,mode):
    # Never feed evaluation labels to the estimators.
    def matrix(rows):
        idx,x,gap=zip(*(features(r,mode) for r in rows))
        return [r['ids'][i] for i,r in zip(idx,rows)],np.asarray(x),np.asarray(gap)
    ids,x,_=matrix(train)
    y=np.array([2 if r['truth'] is None else int(r['truth']!=i) for r,i in zip(train,ids)])
    from collections import Counter
    freq=Counter(r['repo'] for r in train)
    w=np.array([1/freq[r['repo']] for r in train])
    labels,z,gap=matrix(evals)
    preds={}
    for name,clf in [('extra',ExtraTreesClassifier(n_estimators=240,min_samples_leaf=4,random_state=13,n_jobs=1)),
        ('boost',HistGradientBoostingClassifier(max_leaf_nodes=7,max_iter=65,learning_rate=.06,l2_regularization=2,
             min_samples_leaf=14,early_stopping=False,random_state=13)),
        ('logit',make_pipeline(StandardScaler(),LogisticRegression(C=.09,max_iter=1200)))]:
        clf.fit(x,y,**{'logisticregression__sample_weight' if name=='logit' else 'sample_weight':w/w.mean()})
        preds[name]=clf.predict_proba(z)
    preds['pool']=np.mean(list(preds.values()),axis=0)
    return labels,gap,preds

def safety(p):
    return (1-p[:,2])/np.maximum(1-p[:,0],1e-9)

def choose(cases,selected,score,cost,limit=.10,floor=.35):
    """Optimize calibration loss within empirical constraints. Fallback is explicit."""
    from collections import Counter
    freq=Counter(r['repo'] for r in cases)
    w=np.array([1/freq[r['repo']]/len(freq) for r in cases])
    good=np.array([r['truth']==k for r,k in zip(cases,selected)])
    present=np.array([r['truth'] is not None for r in cases])
    best=None
    for t in sorted(set(score),reverse=True):
        if t<=0:continue
        ok=score>=t
        recall=(ok&good).sum()/present.sum()
        risk=(ok&~good).sum()/ok.sum()
        loss=w@np.where(ok,cost*(~good),present)
        violation=max(0,risk-limit)+max(0,floor-recall)
        key=(violation>0,round(violation,10),round(loss,10),-recall,-t)
        if best is None or key<best[0]:best=key,t
    if best is None:return 1e100,False
    return best[1],not best[0][0]


