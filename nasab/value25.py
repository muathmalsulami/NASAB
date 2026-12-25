"""Conditional acquisition with a four-state prior and a binary probe outcome."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from heapq import heappush,heappop
from .probe24 import MAX,RESERVE

def descriptors(c):
    a,b=[np.asarray(s) for s in (c.prior,c.info)]
    return np.array([[f.distinct==1,f.distinct==2,f.distinct>=3,f.support==1,f.support==2,
                     np.log(f.price/6000),*a,*b[:3]] for f in c.probes],float).reshape(-1,12)

def history(c,data):
    stable=active=ms=ma=0
    for j,m in data.items():
        if m==-2:continue
        if c.probes[j].distinct==1:
            stable+=1;ms+=m==-1
        else:
            active+=1;ma+=m==-1
    return np.array([stable**.5,active**.5,ms**.5,ma**.5,(ms+.1)/(stable+1),(ma+.1)/(active+1)],float)

def utility(prior,q):
    # Expected drop in mean squared CDF loss, per binary observation.
    p=prior@q
    cov=np.cumsum(prior[:,None]*(q-p),axis=0)[:3]
    return (cov**2).mean(axis=0)/np.maximum(p*(1-p),1.e-12)

class Value:
    def fit(self,cases,reader,y):
        rng=np.random.default_rng(25)
        rows=[];labels=[];depth=[]
        for i,c in enumerate(cases):
            d=descriptors(c)
            data={}
            for j in rng.permutation(len(d)):
                m,_=reader(i,j)
                if m!=-2:
                    rows.append(np.r_[d[j],history(c,data)])
                    labels.append(m==-1);depth.append(y[i])
                data[j]=m
        self.scale=StandardScaler().fit(rows)
        z=self.scale.transform(rows)
        v=np.log(depth)[:,None]
        model=LogisticRegression(C=.003,max_iter=500).fit(np.c_[z,v,v*z],labels)
        self.w=model.coef_[0];self.b=model.intercept_[0]
        return self
    def likelihood(self,x):
        z=(x-self.scale.mean_)/self.scale.scale_
        n=z.shape[1]
        a=z@self.w[:n]+self.b
        b=z@self.w[n+1:]+self.w[n]
        return expit(a+np.log(np.arange(1,5))[:,None]*b)

def acquire(cases,reader,model,cap,mode):
    left=cap
    cost=np.zeros(len(cases),int)
    states=[{} for _ in cases];heap=[];events=[]
    priors=[];initial=[];desc=[];prices=[];groups=[]
    def enqueue(i):
        c=cases[i];data=states[i]
        if len(data)==len(c.probes):return
        if mode in ('one','linear_one') and data:return
        h=history(c,{} if mode in ('fixed','linear_fixed') else data)
        x=np.c_[desc[i],np.broadcast_to(h,(len(desc[i]),len(h)))]
        q=model.likelihood(x)
        gain=utility(initial[i] if mode in ('fixed','linear_fixed') else priors[i],q)
        if mode=='mi':
            p=priors[i]@q
            gain=priors[i]@(q*np.log(q/p)+(1-q)*np.log((1-q)/(1-p)))
        score=gain/prices[i]**({'linear':1.,'linear_one':1.,'linear_fixed':1.,'raw':0.}.get(mode,.55))
        if mode=='diverse':
            score/=1+np.array([sum(g==groups[i][k] for k in data) for g in groups[i]])
        for j in data:score[j]=-1.
        j=int(np.argmax(score))
        if score[j]>(.00015 if mode=='stop' else 0.):
            heappush(heap,(-score[j],i,j,float(gain[j]),q[:,j]))
    for i,c in enumerate(cases):
        if not 0<=c.base<=MAX:raise ValueError('base exceeds limit')
        priors.append(np.diff([0.,*c.prior,1.]))
        initial.append(priors[-1].copy())
        desc.append(descriptors(c))
        prices.append(np.array([f.price/6000 for f in c.probes]))
        groups.append([f.groups for f in c.probes])
        enqueue(i)
    while heap and left>=RESERVE:
        _,i,j,gain,q=heappop(heap)
        if cases[i].base+cost[i]+RESERVE>MAX:continue
        m,b=reader(i,j)
        if not 2048<=b<=RESERVE:raise ValueError('overcharge')
        events.append((i,j,len(states[i]),b,gain))
        left-=b;cost[i]+=b
        states[i][j]=m
        if m!=-2:
            if mode in ('fixed','linear_fixed'):
                de=desc[i][j]
                q=model.likelihood(np.r_[de,history(cases[i],{j0:v for j0,v in states[i].items() if j0!=j})][None])[:,0]
            p=priors[i]*((q if m==-1 else 1-q)**(.5 if mode=='shrink' else 1.))
            priors[i]=p/p.sum()
        enqueue(i)
    return states,cost,events,np.cumsum(priors,axis=1)[:,:3]


