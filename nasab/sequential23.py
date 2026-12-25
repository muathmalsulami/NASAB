"""Value of one auxiliary file conditional on already observed matches."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logit,softmax
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from .steps22 import UNIT,MAX,cdf,pmf,loss

@dataclass(frozen=True)
class File:
    partition:tuple
    sizes:tuple
    @property
    def reserve(self):return 10240+sum(self.sizes)+32768
    @property
    def price(self):return 10240+1.25*sum(self.sizes)
    def geometry(self):
        ids=self.partition
        n=np.asarray(self.sizes)
        return [len(set(ids)),ids.count(ids[0]),*[float(ids[0]==k) for k in ids[1:]],
                np.log(self.price),np.ptp(n)/n.mean(),(n[0]-n.mean())/n.mean()]

@dataclass(frozen=True)
class Panel:
    base:int
    p:tuple
    files:tuple

def signals(panel,read):
    z=[]
    for j,v in read.items():
        t=panel.files[j]
        d=np.array(v)
        if min(d)<0:continue
        best=d.min();other=d[1:].min()
        z.append([1,d[0]==0,best==0,d[0]>best,d[0]<other,d[0]==0 and t.partition.count(t.partition[0])==1,
            d[0]==0 and t.partition.count(t.partition[0])==2,
            d[0]==0 and t.partition.count(t.partition[0])==3,
            np.log1p(100*d[0]),np.log1p(100*best),np.log1p(100*other),np.log1p(100*abs(d[0]-best)),
            *(d[1:]==0),*np.log1p(100*d[1:])])
    return np.sum(z,axis=0) if z else np.zeros(18)

def state(panel,read):
    p=np.array(panel.p)
    f=signals(panel,read)
    return np.r_[logit(p.clip(.001,.999)),f,f[:8]*(p[0]-.25)]

def action(panel,read,p,j):
    f=panel.files[j]
    v=np.asarray(p)
    overlap=0
    if read:
        a=panel.files[next(iter(read))].partition
        b=f.partition
        overlap=sum((a[k]==a[l])==(b[k]==b[l]) for k in range(4) for l in range(k))
    return np.r_[v,v*(1-v),np.array(panel.p)-v,len(read),len(panel.files),f.geometry(),overlap,signals(panel,read)]

def fit_update(x,y):
    return LogisticRegression(C=.09,max_iter=500).fit(x,y)
def update(model,x):
    if isinstance(model,Offset):return model.apply(x)
    return softmax(x@model.coef_.T+model.intercept_,axis=-1).cumsum(axis=-1)[...,:3]

class Offset:
    def __init__(self,x,y):
        from scipy.special import expit
        from scipy.optimize import minimize
        f=x[:,3:]
        prior=x[:,:3]
        def fun(w):
            a=prior+f@w.reshape(-1,3)
            t=cdf(y)
            return np.sum(np.logaddexp(0,a)-t*a)+8*(w@w),(f.T@(expit(a)-t)).ravel()+16*w
        result=minimize(fun,np.zeros(f.shape[1]*3),jac=True,method='L-BFGS-B',options={'maxiter':400})
        if not result.success:raise RuntimeError(result.message)
        self.w=result.x.reshape(-1,3)

    def apply(self,x):
        from scipy.special import expit
        return np.sort(expit(x[...,:3]+x[...,3:]@self.w),axis=-1)

class Learner:
    def __init__(self,anchored=False):self.fit_update=Offset if anchored else fit_update
    def fit(self,panels,values,y,groups):
        # Cross-fit all counterfactual updates at owner level.
        states=[];idx=[];lookup={}
        for i,a in enumerate(panels):
            for mask in range(1,1<<len(a.files)):
                read={j:values[i][j] for j in range(len(a.files)) if mask>>j&1}
                lookup[i,mask]=len(states)
                idx.append(i);states.append(state(a,read))
        states=np.array(states);idx=np.array(idx)
        labels=np.asarray(y)[idx]
        post=np.empty((len(idx),3))
        for train,test in GroupKFold(4).split(states,labels,np.asarray(groups)[idx]):
            post[test]=update(self.fit_update(states[train],labels[train]),states[test])
        self.correct=self.fit_update(states,labels)
        design=[];targets=[]
        for i,a in enumerate(panels):
            for j in range(len(a.files)):
                for mask in ([0,1<<(1-j)] if len(a.files)==2 else [0]):
                    read={1-j:values[i][1-j]} if mask else {}
                    p=post[lookup[i,mask]] if mask else np.array(a.p)
                    q=post[lookup[i,mask|(1<<j)]]
                    truth=(y[i]<=np.arange(1,4)).astype(float)
                    delta=np.mean((p-truth)**2-(q-truth)**2)
                    variance=np.mean((p-q)**2)
                    u,v=pmf(p[None])[0],pmf(q[None])[0]
                    info=np.sum(v*np.log(v.clip(1e-8)/u.clip(1e-8)))
                    design.append(action(a,read,p,j))
                    targets.append([delta,variance,info])
        self.value=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=32,max_features=.7,random_state=23,n_jobs=1).fit(design,targets)
        return self

    def predict(self,panel,read):
        return update(self.correct,state(panel,read)) if read else np.asarray(panel.p)

def priority(name,p,file,scores,random):
    gain,var,info=scores
    scale=file.price/50000
    if name=='balanced':return (.2*gain+.8*var)/scale**.4
    if name=='absolute':return .2*gain+.8*var
    if name=='rare':return var*(5-file.partition.count(file.partition[0]))/scale**.4
    if name=='uncosted':return gain
    if name=='conditional':return info/scale**.35
    if name=='delta':return info**.5*(p[0]*(1-p[0]))**.5/scale**.35
    if name=='uniform_price':return info
    if name=='random':return random
    if name=='cheap':return 1/scale
    if name=='variance':return var/scale
    if name=='information':return info/scale
    if name=='direct':return gain/scale
    if name=='entropy':
        u=pmf(np.array(p)[None])[0]
        return -np.sum(u*np.log(u.clip(1e-8)))/scale
    if name=='boundary':return p[0]*(1-p[0])/scale
    if name=='coverage':return (4-file.partition.count(file.partition[0]))/scale
    if name in ('mixed','static','first','no_stop'):return (.35*gain+.65*var)/scale
    if name=='safe':return (.15*gain+.85*var)/scale
    if name=='aggressive':return (.65*gain+.35*var)/scale
    raise ValueError(name)

def schedule(model,panels,reader,name,limit,chunk=48):
    import heapq
    if limit<0 or chunk<=0:raise ValueError('budget')
    spent=np.zeros(len(panels),int);reads=[{} for a in panels]
    p=np.array([a.p for a in panels],float)
    rng=np.random.default_rng(int(name[4:]) if name.startswith('rnd_') else 23)
    remaining=limit;heap=[];events=[];scores={}
    def queue(ids):
        jobs=[(i,j) for i in ids for j in range(len(panels[i].files)) if j not in reads[i]]
        if not jobs:return
        x=[action(panels[i],reads[i],p[i],j) for i,j in jobs]
        for (i,j),s in zip(jobs,model.value.predict(x)):
            a=panels[i]
            strategy='random' if name.startswith('rnd_') else name.split('@')[0]
            w=priority(strategy,p[i],a.files[j],s,rng.random())
            if name.endswith('@one') and reads[i]:continue
            if name.endswith('@stop') and reads[i]:
                first=next(iter(reads[i]))
                evidence=reads[i][first]
                if a.files[first].partition==a.files[j].partition and min(evidence)==0:continue
                if s[0]<0 and s[1]<.001:continue
            if not reads[i]:scores[i,j]=w
            if name=='static' or name.endswith('@fixed'):w=scores[i,j]
            if name!='no_stop' and w<=0:continue
            heapq.heappush(heap,(-w,i,j,len(reads[i])))
    queue(range(len(panels)))
    while heap:
        refresh=[]
        while heap and len(refresh)<chunk:
            neg,i,j,k=heapq.heappop(heap)
            if k!=len(reads[i]):continue
            f=panels[i].files[j]
            if f.reserve>remaining or panels[i].base+spent[i]+f.reserve>MAX:continue
            v,cost=reader(i,j)
            if not 10240+sum(f.sizes)<=cost<=f.reserve:raise ValueError('unreserved bytes')
            reads[i][j]=v;spent[i]+=cost;remaining-=cost
            p[i]=model.predict(panels[i],reads[i])
            events.append((i,j,k,cost,-neg))
            if name!='first' and len(reads[i])<len(panels[i].files):refresh.append(i)
        queue(refresh)
    return p,spent,events
