"""Symmetric five-way calibrator and candidate-wise discriminative controls."""
from .generative15 import learn,logs,posterior
import numpy as np
from collections import Counter
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax,logsumexp,logit
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def target(rows):
    return np.array([r['ids'].index(r['truth']) if r['truth'] is not None else 4 for r in rows])

def weights(rows):
    n=Counter(r['repo'] for r in rows)
    return np.array([1/n[r['repo']] for r in rows])*len(rows)/len(n)

def nll(y,p):return -np.log(np.clip(p[np.arange(len(y)),y],1.e-12,1.))

def observable(r):
    # Only numeric content measurements. No Git label or ordering.
    f=np.asarray(r['pairs'])
    edit=np.asarray(r['edits'])
    graph=np.asarray(r['graphs'])
    past=np.tile(r['past'],(4,1))
    ctx=np.zeros(4)
    for x in r['context']:ctx+=x['matches']
    x=np.column_stack([f.mean(axis=0),f.max(axis=0),edit,r['structure'],r['joint'],past,
        ctx,ctx-ctx.max(),np.sort(graph.mean(axis=0),axis=1)[:,1:]])
    val=f[:,:,[0,1,2,4]].sum(axis=(0,2))
    margins=np.array([min(np.delete(val,i))-v for i,v in enumerate(val)])
    return np.column_stack([x,x-x.min(axis=0),val, margins,margins/(val+1e-6),val==val.min()])

def base_scores(a,rows):
    x=np.array([observable(r) for r in a])
    z=np.array([observable(r) for r in rows])
    y=(target(a)[:,None]==np.arange(4)).ravel()
    w=np.repeat(weights(a),4)
    result={}
    for name,model in [
       ('trees',ExtraTreesClassifier(n_estimators=240,min_samples_leaf=3,random_state=15,n_jobs=1)),
       ('boost',HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=9,l2_regularization=1.5,
                learning_rate=.06,min_samples_leaf=12,early_stopping=False,random_state=15)),
       ('logit',make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=1200)))]:
        model.fit(x.reshape(len(a)*4,-1),y,**{'logisticregression__sample_weight' if name=='logit' else 'sample_weight':w})
        result[name]=model.predict_proba(z.reshape(len(rows)*4,-1))[:,1].reshape(-1,4)
    result['average']=np.mean(list(result.values()),axis=0)
    return result

def five(matrix,theta):
    return softmax(np.column_stack((matrix@theta,np.zeros(len(matrix)))),axis=1)

def stack(variables,b,strength=2.):
    # A shared logit per candidate. The absent class has reference logit zero.
    x=np.stack(variables,axis=2)
    k=len(b)
    mu=x[:k].mean(axis=(0,1))
    scale=np.maximum(.01,x[:k].std(axis=(0,1)))
    x=np.concatenate([np.ones((*x.shape[:2],1)),np.clip((x-mu)/scale,-8,8)],axis=2)
    y=target(b)
    one=np.eye(5)[y]
    w=weights(b)
    penalty=np.full(x.shape[-1],strength)
    penalty[0]=.01
    def loss(t):
        p=five(x[:k],t)
        grad=np.einsum('i,ij,ijk->k',w,(p-one)[:,:4],x[:k])
        val=np.sum(w*(logsumexp(np.column_stack([x[:k]@t,np.zeros(k)]),axis=1)-
                         np.sum((x[:k]@t)*one[:,:4],axis=1)))
        return val+.5*(penalty*t)@t,grad+penalty*t
    opt=minimize(loss,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
    if not opt.success:raise ValueError(opt.message)
    return five(x[k:],opt.x)

def predicted(a,b,c):
    rows=b+c
    k=len(b)
    params=learn(a)
    L=logs([r['distances'] for r in rows],params)
    end,one,two=L
    y=target(b)
    w=weights(b)
    def value(t):return w@nll(y,posterior(tuple(x[:k] for x in L),np.exp(t)))
    temp=np.exp(minimize_scalar(value,bounds=(-2,10),method='bounded').x)
    yield 'latent_raw',posterior(L)[k:]
    yield 'latent_tempered',posterior(L,temp)[k:]
    penalty=lambda x:np.log1p(np.maximum(0,x.max(axis=1,keepdims=True)-x))
    ratio=one-two
    gen=[penalty(end),penalty(one),penalty(one+end),ratio,np.sign(ratio)*np.log1p(abs(ratio)),
         np.log1p(-one),np.log1p(-two)]
    yield 'latent_calibrated',stack(gen,b)
    scores=base_scores(a,rows)
    links=[]
    for name,s in scores.items():
        lp=logit(np.clip(s,.0001,.9999))
        local=[lp,s,penalty(lp)]
        yield name,stack(local,b)
        if name!='average':links.extend(local)
    yield 'discriminative',stack(links,b)
    yield 'hybrid',stack(links+gen,b)
    yield 'hybrid_shrink',stack(links+gen,b,12.)
