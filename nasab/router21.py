"""Visible-only routing. Fit on a separate labelled sample, never on calibration."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier

def visible(r):
    g=np.asarray(r['graphs']).max(axis=0)
    q=np.array(r['pairs'])
    i=q[:,:,[0,1,2,4]].sum(axis=(0,2)).argmin()
    gaps=np.sort(np.delete(g[i],i))
    distance=q[:,:,4].max(axis=0)
    other=np.sort(np.delete(distance,i))
    d=distance[i]
    tri=g[np.triu_indices(4,1)]
    z=np.r_[gaps,d,other,tri.min(),tri.mean(),(other[0]+.003)/(d+.003),
            (d+.003)/(gaps[0]+.003),np.sort(q[:,i,4]),np.mean(np.asarray(r['lengths'])[:2])]
    return np.r_[np.log(z+.003),gaps[0]<=.05,d<=.05,other[0]<=.05]

def loss_grad(w,x,g,s,y,reg):
    a=expit(x@w)
    p=expit(g+a*(s-g))
    residual=p-y
    jac=2*residual*p*(1-p)*(s-g)*a*(1-a)
    return np.mean(residual**2)+reg*(w@w),x.T@jac/len(y)+2*reg*w

def routers(rows,g,s,y,near):
    k=len(y)
    z=np.stack([visible(r) for r in rows])
    raw=np.c_[z,g,s,s-g,abs(s-g)]
    full=np.clip(StandardScaler().fit(raw[:k]).transform(raw),-4,4)
    x=np.c_[np.ones(len(g)),full]
    def gate(features,reg):
        fit=minimize(loss_grad,np.zeros(features.shape[1]),args=(features[:k],g[:k],s[:k],y,reg),
                     method='L-BFGS-B',jac=True,options={'gtol':1e-8})
        if not fit.success:raise RuntimeError(fit.message)
        return expit(features@fit.x)
    def lr(features,target,weight=None):
        f=LogisticRegression(C=.07,max_iter=500).fit(features[:k],target,sample_weight=weight)
        return f.predict_proba(features)[:,1]
    delta=(expit(g[:k])-y)**2-(expit(s[:k])-y)**2
    weights={'equal':np.full(len(g),.5),'constant':gate(x[:,:1],.0001),
             'cut':z[:,-3],'similarity':lr(z,near),'win':lr(full,delta>0),
             'regret':lr(full,delta>0,abs(delta)*10),
             'geometry':gate(x[:,:-4],.001),'soft':gate(x,.001),
             'shrink':gate(x,.005),'flex':gate(x,.00015)}
    weights['hard']=(weights['soft']>=.5).astype(float)
    out={name:(g+a*(s-g))[k:] for name,a in weights.items()}
    for mode,features in [('scores',full[:,-4:]),('input',full)]:
        for name,clf in [('lr',LogisticRegression(C=.05,max_iter=500)),
            ('et',ExtraTreesClassifier(n_estimators=180,min_samples_leaf=8,random_state=21,n_jobs=1)),
            ('boost',HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=6,l2_regularization=4,random_state=21))]:
            clf.fit(features[:k],y)
            p=clf.predict_proba(features[k:])[:,1].clip(.001,.999)
            out[mode+'_'+name]=np.log(p/(1-p))
    return out,{n:w[k:] for n,w in weights.items()}
