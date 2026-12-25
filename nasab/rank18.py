"""Pairwise logistic boosting with cross-fitted absence mining."""
import numpy as np
import lightgbm as lgb
from scipy.special import expit,logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def tree():
    return ExtraTreesClassifier(n_estimators=180,min_samples_leaf=4,random_state=18,n_jobs=1)

def mine(x,y,absent,owners):
    oof=np.zeros(len(y))
    for a,b in GroupKFold(4).split(x,y,owners):
        assert set(owners[a]).isdisjoint(owners[b])
        oof[b]=tree().fit(x[a],y[a]).predict_proba(x[b])[:,1]
    return 1+6*absent*oof**2,oof

def pairgrad(score,pos,neg,w):
    # Negative partial derivative for the positive endpoint of each comparison.
    d=expit(score[neg][None,:]-score[pos][:,None])
    pair=w[pos][:,None]*w[neg][None,:]
    pair*=len(score)/(2*pair.sum())
    q=pair*d;h=q*(1-d)
    grad=np.zeros(len(score));curv=grad.copy()
    grad[pos]=-q.sum(axis=1);grad[neg]=q.sum(axis=0)
    curv[pos]=h.sum(axis=1);curv[neg]=h.sum(axis=0)
    return grad,curv

PARAMS=dict(learning_rate=.055,num_leaves=7,min_data_in_leaf=14,lambda_l2=1.5,
            verbosity=-1,deterministic=True,force_col_wise=True,seed=18,num_threads=1)
def fitpair(x,y,w,z):
    pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
    def objective(scores,data):return pairgrad(scores,pos,neg,w)
    model=lgb.train(dict(PARAMS,objective=objective),lgb.Dataset(x,label=y.astype(int)),num_boost_round=80)
    return model.predict(z,raw_score=True,num_threads=1)

def learners(x,y,w,hard,z):
    ans={}
    for name,scale in [('uniform',w),('hard',w*hard)]:
        ans['pair_'+name]=fitpair(x,y,scale,z)
        model=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(x,label=y.astype(int),weight=scale/scale.mean()),num_boost_round=80)
        ans['point_'+name]=model.predict(z,raw_score=True,num_threads=1)
    # LambdaRank in a common candidate pool, NDCG truncated near the desired depth.
    model=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=max(5,int(.2*len(y)))),
         lgb.Dataset(x,label=y.astype(int),group=[len(y)],weight=w),num_boost_round=80)
    ans['lambda_rank']=model.predict(z,raw_score=True,num_threads=1)
    ans['extra']=logit(np.clip(tree().fit(x,y,sample_weight=w).predict_proba(z)[:,1],.001,.999))
    scale=StandardScaler().fit(x)
    X=np.clip(scale.transform(x),-5,5)
    Z=np.clip(scale.transform(z),-5,5)
    rng=np.random.default_rng(18)
    neg=np.flatnonzero(~y)
    pos=rng.choice(np.flatnonzero(y),12000)
    q=rng.choice(neg,len(pos),p=hard[neg]/hard[neg].sum())
    diff=X[pos]-X[q]
    model=LogisticRegression(C=.001,fit_intercept=False,max_iter=500)
    model.fit(np.vstack([diff,-diff]),np.repeat([1,0],len(pos)))
    ans['linear_pair']=model.decision_function(Z)
    return ans
