"""Exact finite Bayesian review for equally priced candidate links."""
from collections.abc import Mapping
from functools import lru_cache
from itertools import combinations,product
from math import prod
from random import Random

D=10000
class Lineage:
    """Mixture of independent bits and common uniform thresholds per block.
    Probabilities and the mixture fraction use integer basis points.
    """
    def __init__(self,probs,groups,rho,quota):
        if not isinstance(probs, (list, tuple)) or not isinstance(groups, (list, tuple)):
            raise ValueError('probabilities and groups must be arrays')
        self.n=n=len(probs)
        if not 1<=n<=16 or len(groups)!=n or any(type(p)!=int or not 0<p<D for p in probs):
            raise ValueError('need 1..16 probabilities strictly between 0 and 10000')
        if type(rho)!=int or not 0<=rho<D or type(quota)!=int or not 0<=quota<=n:
            raise ValueError('invalid mixture or quota')
        self.probs=tuple(probs)
        self.quota=quota
        self.rho=rho
        try:
            labels = dict.fromkeys(groups)
        except TypeError as exc:
            raise ValueError('groups must contain hashable labels') from exc
        self.blocks=[tuple(i for i,t in enumerate(groups) if t==g) for g in labels]
        self.group=lru_cache(None)(self._group)
        self.mass=lru_cache(None)(self._mass)
        self.leaf=lru_cache(None)(self._leaf)
        self.plan=lru_cache(None)(self._plan)
        self.worlds=None
    def _group(self,ix,k,y):
        # Scale by D**(len(ix)+1), even when observing a strict subset.
        lo,hi=0,D
        indep=1
        for i in ix:
            p=self.probs[i]
            if not k>>i&1:indep*=D
            elif y>>i&1:
                hi=min(hi,p)
                indep*=p
            else:
                lo=max(lo,p)
                indep*=D-p
        shared=max(0,hi-lo)*D**(len(ix)-1)
        total=(D-self.rho)*indep+self.rho*shared
        positive=[]
        for i in ix:
            p=self.probs[i]
            if k>>i&1:v=total if y>>i&1 else 0
            else:v=(D-self.rho)*(indep//D)*p+self.rho*max(0,min(p,hi)-lo)*D**(len(ix)-1)
            positive.append(v)
        return total,positive
    def _mass(self,k,y):
        if type(k)!=int or type(y)!=int or not 0<=k<1<<self.n or y<0 or y&~k:raise ValueError('evidence')
        parts=[]
        for ix in self.blocks:
            mask=sum(1<<i for i in ix)
            parts.append(self.group(ix,k&mask,y&mask))
        m=prod(v for v,_ in parts)
        scores=[0]*self.n
        for ix,(total,positive) in zip(self.blocks,parts):
            scale=m//total
            for i,v in zip(ix,positive):scores[i]=v*scale
        return m,tuple(scores)
    def _leaf(self,k,y):
        _,s=self.mass(k,y)
        chosen=sorted(range(self.n),key=s.__getitem__,reverse=True)[:self.quota]
        return sum(s[i] for i in chosen),sum(1<<i for i in chosen)
    def _plan(self,k,y,h):
        m,s=self.mass(k,y)
        if type(h)!=int or not 0<=h<=min(3,self.n-k.bit_count()):raise ValueError('horizon')
        if not h:return self.leaf(k,y)[0],None
        best=None
        for i in range(self.n):
            b=1<<i
            if k&b:continue
            t=k|b
            now=self.leaf(t,y)[0]+self.leaf(t,y|b)[0]
            total=now if h==1 else self.plan(t,y,h-1)[0]+self.plan(t,y|b,h-1)[0]
            rank=(total,now,s[i]*(m-s[i]),-i)
            if best is None or rank>best:best=rank
        return best[0],-best[-1]
    def batch(self,budget):
        if type(budget) is not int or not 0 <= budget <= min(3, self.n):
            raise ValueError('budget')
        def value(ids):
            k=sum(1<<i for i in ids)
            return sum(self.leaf(k,sum(1<<i for i,v in zip(ids,bits) if v))[0]
                       for bits in product((0,1),repeat=budget))
        return max(combinations(range(self.n),budget),key=value)
    def ec2(self,k,y):
        self.mass(k,y)
        if k.bit_count() == self.n:
            raise ValueError('no unobserved candidates')
        if self.worlds is None:
            full=(1<<self.n)-1
            self.worlds=[(x,self.leaf(full,x)[1],self.mass(full,x)[0]) for x in range(full+1)]
        def cost(i):
            groups=[{},{}]
            for x,a,w in self.worlds:
                if x&k!=y:continue
                side=groups[x>>i&1]
                side[a]=side.get(a,0)+w
            return sum(sum(g.values())*(sum(g.values())**2-sum(v*v for v in g.values())) for g in groups)
        return min((i for i in range(self.n) if not k>>i&1),key=cost)
    def suggest(self,answers,remaining):
        if not isinstance(answers, Mapping) or any(type(i)!=int or not 0<=i<self.n or type(v)!=bool for i,v in answers.items()):
            raise ValueError('require unique valid integer IDs with boolean answers')
        if type(remaining)!=int or remaining<0 or len(answers)+remaining>min(3,self.n):raise ValueError('budget')
        k=sum(1<<i for i in answers)
        y=sum(1<<i for i,v in answers.items() if v)
        m,s=self.mass(k,y)
        v,q=self.plan(k,y,remaining)
        now,mask=self.leaf(k,y)
        return dict(query=q,probability=None if q is None else s[q]/m,
                    gain=(v-now)/m,quarantine=[i for i in range(self.n) if mask>>i&1])
def play(p,ask,method='exact',budget=3,seed=0):
    if type(budget)!=int or not 0<=budget<=min(3,p.n):raise ValueError('budget')
    if method not in ('batch','entropy','ec2','random','exact','kg','two'):
        raise ValueError('method')
    rng=Random(seed)
    batch=p.batch(budget) if method=='batch' else ()
    k=y=0
    log=[]
    for j in range(budget+1):
        _,mask=p.leaf(k,y)
        if j==budget:return log+[mask]
        m,s=p.mass(k,y)
        free=[i for i in range(p.n) if not k>>i&1]
        if method=='batch':q=batch[j]
        elif method=='entropy':q=max(free,key=lambda i:s[i]*(m-s[i]))
        elif method=='ec2':q=p.ec2(k,y)
        elif method=='random':q=rng.choice(free)
        elif method in ('exact','kg','two'):
            q=p.plan(k,y,min(budget-j,dict(exact=3,kg=1,two=2)[method]))[1]
        else:raise ValueError('method')
        if q not in free:raise ValueError('duplicate')
        a=ask(q)
        if type(a)!=bool:raise ValueError('verdict')
        log.append([mask,q,a])
        k|=1<<q
        if a:y|=1<<q
