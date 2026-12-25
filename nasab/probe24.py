"""Directory-side equality partitions. Query file bytes stay behind the reader."""
from dataclasses import dataclass
from heapq import heappush,heappop
import numpy as np
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesClassifier
from .steps22 import MAX,UNIT,pmf

RESERVE=32768+2048
@dataclass(frozen=True)
class Probe:
    groups:tuple
    price:float
    @property
    def distinct(self):return len(set(self.groups))
    @property
    def support(self):return self.groups.count(self.groups[0])

@dataclass(frozen=True)
class Case:
    base:int
    slots:int
    prior:tuple
    probes:tuple
    info:tuple

def build(r,prior):
    rank=np.asarray(r['pairs'])[:,:,[0,1,2,4]].sum((0,2)).argsort(kind='stable')
    probes=[]
    for t in r['catalog']['items']:
        g=[t['groups'][k] for k in rank]
        probes.append(Probe(tuple(g.index(v) for v in g),float(np.mean(t['sizes'])+2048)))
    a,b=r['catalog']['active'],r['catalog']['stable']
    info=(np.log1p(a),np.log1p(b),a/(a+b+1),sum(f.support==1 for f in probes),
          sum(f.distinct>=3 for f in probes),len(set(f.groups for f in probes)))
    return Case(r['base']+r['listing'],len(r['context']),tuple(prior),tuple(probes),info)

def observe(probe,rank,match):
    if match<0:return match
    return probe.groups[list(rank).index(match)]

def features(case,read):
    # Stratify nonmatches by reference churn, to separate an extra interval
    # from simply picking a different reference endpoint.
    counts=np.zeros((5,6))
    per=np.zeros(4)
    for j,m in read.items():
        f=case.probes[j]
        if m==-2:continue
        k=0 if f.distinct==1 else 1 if f.distinct>=3 else 1+f.support
        counts[k,0]+=1
        counts[k,1]+=m==-1
        counts[k,2]+=m==0
        counts[k,3]+=m>0
        counts[k,4]+=m>=0 and f.groups.count(m)==1
        counts[k,5]+=m==-1 and f.price>=8192
        per+=[int(m==v) for v in f.groups]
    overall=counts.sum(axis=0)
    hit=counts[1:].sum(axis=0)
    z=np.asarray(case.prior)
    return np.r_[logit(z.clip(.001,.999)),case.info,np.log1p(counts.ravel()),np.log1p(overall),
                 np.log1p(hit),per/(1+overall[0]),(per[0]-per.max())/(1+overall[0]),
                 np.log1p(overall[1:4])*z[0],np.log1p(hit[1:4])*z[1]]

def priority(method,case,j,read,rng):
    f=case.probes[j]
    p=np.asarray(case.prior)
    k=len(read)
    seen=sum(case.probes[h].groups==f.groups for h in read)
    var=4*np.mean(p*(1-p))
    scale=f.price/5000
    if method=='random':return rng.random()
    if method=='cheap':return 1/scale
    if method=='cover':return (1+f.distinct-f.support/4)/(1+seen)/scale
    if method=='entropy':
        u=pmf(p[None])[0]
        return -(u*np.log(u.clip(.0001))).sum()/((1+k)*scale)
    if method=='static':return (var+.1)*(1. if f.distinct>1 else .55)/scale**.45
    mismatch=sum(m==-1 for m in read.values())
    weight=1.2 if f.distinct>1 else .55
    decline=(1+.55*k)*(1+.65*seen)
    if method=='uniform':return weight/decline
    if method=='stable':weight=1 if f.distinct==1 else .42
    if method in ('dynamic','stable','fixed','early','wide','deep'):
        weight*=1+.45*(f.support==1)+.35*(f.distinct>=3)
        if method=='wide':decline*=1+.7*k
        if method=='deep':decline=decline**.5
        if method=='early' and (k>=5 or mismatch>=2):return 0.
        if read and method!='fixed':
            agree=sum(m==0 for m in read.values())
            weight*=1.4 if agree and mismatch else 1/(1+.45*mismatch)
            if seen and any(m==0 and case.probes[h].groups==f.groups for h,m in read.items()):weight*=.45
    if method=='stop' and (mismatch>=2 or sum(v==0 for v in read.values())>=3):return 0.
    if method=='active' and f.distinct==1:return 0.
    return (var+.1)*weight/(scale**.45*decline)

def buy(cases,reader,method,limit,seed=24):
    rng=np.random.default_rng(seed)
    draws=[[rng.random() for _ in c.probes] for c in cases] if method.startswith('shuffle') else None
    reads=[{} for c in cases];cost=np.zeros(len(cases),int);events=[]
    heap=[];left=limit
    def push(i):
        c=cases[i]
        options=[(draws[i][j] if draws is not None else priority(method,c,j,reads[i],rng),j) for j in range(len(c.probes)) if j not in reads[i]]
        if options:
            w,j=max(options)
            if w>0:heappush(heap,(-w,i,j))
    for i,c in enumerate(cases):
        if c.base>MAX or c.base<0:raise ValueError('base')
        push(i)
    while heap and left>=RESERVE:
        _,i,j=heappop(heap)
        if cases[i].base+cost[i]+RESERVE>MAX:continue
        m,price=reader(i,j)
        if not 2048<=price<=RESERVE:raise ValueError('price')
        events.append((i,j,len(reads[i]),price))
        reads[i][j]=m
        cost[i]+=price;left-=price
        push(i)
    return reads,cost,events

class Predictor:
    def fit(self,cases,reader,y):
        rng=np.random.default_rng(24)
        X=[];Y=[]
        for i,c in enumerate(cases):
            order=rng.permutation(len(c.probes))
            data={j:reader(i,j)[0] for j in order}
            for n in sorted(set(min(k,len(data)) for k in (0,1,2,4,8,20))):
                X.append(features(c,{j:data[j] for j in order[:n]}));Y.append(y[i])
        X=np.stack(X);Y=np.array(Y)
        self.heads=[]
        for j in range(1,4):
            z=Y<=j
            self.heads.append(make_pipeline(StandardScaler(),LogisticRegression(C=.006,max_iter=500)).fit(X,z))
        self.et=ExtraTreesClassifier(n_estimators=120,min_samples_leaf=18,random_state=24,n_jobs=1).fit(X,Y)
        self.gb=HistGradientBoostingClassifier(max_iter=55,learning_rate=.07,max_leaf_nodes=9,l2_regularization=5,early_stopping=False,random_state=24).fit(X,Y)
        return self
    def predict(self,cases,reads):
        x=np.stack([features(c,r) for c,r in zip(cases,reads,strict=True)])
        p=np.sort(np.stack([f.predict_proba(x)[:,1] for f in self.heads],1),1)
        e=self.et.predict_proba(x).cumsum(1)[:,:3]
        g=self.gb.predict_proba(x).cumsum(1)[:,:3]
        return {'lr':p,'et':e,'gb':g,'mix':.65*p+.15*e+.2*g}
