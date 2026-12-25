"""Finite verification planner. Only accepts prior masses and observable action payoffs."""
from itertools import product,combinations
from math import prod
from functools import lru_cache
from random import Random

def compile_actions(carriers,blocks):
    """Retain one cheapest (lexicographic ID) drop set per undominated gain vector."""
    opts=[]
    seen=set()
    for ids,k in blocks:
        ids=tuple(ids)
        if (any(type(i)!=int or i<0 or i>=4096 for i in ids) or
            len(set(ids))!=len(ids) or seen.intersection(ids) or not 0<=k<=len(ids)):
            raise ValueError('invalid disjoint quota blocks')
        seen.update(ids)
        from math import comb
        if comb(len(ids),k)*prod(map(len,opts))>200000:
            raise ValueError('action enumeration too large')
        opts.append([sum(1<<i for i in choice) for choice in combinations(ids,k)])
    universe=sum(1<<i for i in seen)
    if not carriers or any(type(m)!=int or m<=0 or m&~universe for m in carriers):
        raise ValueError('missing or invalid carrier')
    best={}
    for parts in product(*opts):
        d=sum(parts)
        saved=sum(1<<i for i,m in enumerate(carriers) if m&d==m)
        if saved not in best or d<best[saved]:best[saved]=d
    # Strict supersets never lose on a nonnegative exposure objective.
    if len(best)>5000:raise ValueError('too many gain vectors')
    return sorted((m,d) for m,d in best.items() if not any(m!=o and m&o==m for o in best))

def independent(tables):
    result=[]
    for a,b,c,d in tables:
        result.append(((a+c)*(a+b),(b+d)*(a+b),(a+c)*(c+d),(b+d)*(c+d)))
    return result

class Planner:
    """Bit i is relation i. Pair masses use 00,10,01,11 in low-bit-first order."""
    def __init__(self,actions,tables,weights=None):
        self.tables=tuple(tuple(t) for t in tables)
        self.n=n=2*len(self.tables)
        if not 2<=n<=16 or any(len(t)!=4 or any(type(v)!=int or v<=0 for v in t) for t in self.tables):
            raise ValueError('require 1..8 pairs of positive integer masses')
        self.all=(1<<n)-1
        self.actions=tuple(sorted(actions))
        if not self.actions or any(type(m)!=int or not 0<=m<=self.all or type(d)!=int or d<0 for m,d in self.actions):
            raise ValueError('invalid action')
        self.weights=tuple([1]*n if weights is None else weights)
        if len(self.weights)!=n or any(type(x)!=int or x<=0 for x in self.weights):
            raise ValueError('positive weights required')
        self.index=[tuple(i for i in range(n) if m>>i&1) for m,d in self.actions]
        # Instance-local caches. Keys contain only already verified outcomes.
        self.stats=lru_cache(None)(self._stats)
        self.leaf=lru_cache(None)(self._leaf)
        self.plan=lru_cache(None)(self._plan)
        self.scenarios=None

    def _stats(self,known,yes):
        if type(known)!=int or type(yes)!=int or not 0<=known<=self.all or yes<0 or yes&~known:
            raise ValueError('inconsistent evidence')
        totals=[]
        local=[]
        for j,table in enumerate(self.tables):
            k=(known>>(2*j))&3
            y=(yes>>(2*j))&3
            a,b,c,d=[z if u&k==y else 0 for u,z in enumerate(table)]
            totals.append(a+b+c+d)
            local.extend([b+d,c+d])
        mass=prod(totals)
        return mass,tuple(v*(mass//totals[i//2]) for i,v in enumerate(local))

    def _leaf(self,known,yes):
        _,positive=self.stats(known,yes)
        values=[x*w for x,w in zip(positive,self.weights)]
        best=-1
        for j,indices in enumerate(self.index):
            gain=sum(values[i] for i in indices)
            if gain>best:
                best=gain
                action=self.actions[j]
        return best,action

    def _plan(self,known,yes,horizon):
        now=self.leaf(known,yes)[0]
        if type(horizon)!=int or not 0<=horizon<=min(3,self.n-known.bit_count()):
            raise ValueError('horizon must be feasible and at most three')
        if not horizon:return now,None
        mass,positive=self.stats(known,yes)
        best=None
        for i in range(self.n):
            bit=1<<i
            if known&bit:continue
            k=known|bit
            immediate=self.leaf(k,yes)[0]+self.leaf(k,yes|bit)[0]
            total=immediate if horizon==1 else self.plan(k,yes,horizon-1)[0]+self.plan(k,yes|bit,horizon-1)[0]
            rank=(total,immediate,positive[i]*(mass-positive[i]),-i)
            if best is None or rank>best:best=rank
        return best[0],-best[-1]

    def recommend(self,answers,remaining=1):
        if type(remaining)!=int or remaining<1:raise ValueError('positive budget required')
        known=yes=0
        for i,value in answers.items():
            if type(i)!=int or not 0<=i<self.n or type(value)!=bool:
                raise ValueError('expected integer IDs and boolean verdicts')
            known|=1<<i
            if value:yes|=1<<i
        mass,positives=self.stats(known,yes)
        before,(_,d)=self.leaf(known,yes)
        after,i=self.plan(known,yes,remaining)
        bit=1<<i
        no=self.leaf(known|bit,yes)
        ok=self.leaf(known|bit,yes|bit)
        return dict(query=i,prior_yes=positives[i]/mass,immediate_gain=(no[0]+ok[0]-before)/mass,
                    planned_gain=(after-before)/mass,drop_now=d,drop_if_no=no[1][1],
                    drop_if_yes=ok[1][1],optional_stop=after==before)

    def batch(self,remaining):
        if not 1<=remaining<=min(3,self.n):raise ValueError('batch')
        def score(q):
            k=sum(1<<i for i in q)
            return sum(self.leaf(k,sum(1<<i for i,b in zip(q,z) if b))[0]
                       for z in product((0,1),repeat=len(q)))
        return max(combinations(range(self.n),remaining),key=score)

    def ec2(self,k,y):
        # Finite deterministic tests. Canonical loss-minimizing action labels worlds.
        if self.scenarios is None:
            self.scenarios=[]
            for x in range(1<<self.n):
                label=self.leaf(self.all,x)[1][0]
                self.scenarios.append((x,label,self.stats(self.all,x)[0]))
        def residual(i):
            counts=[{},{}]
            for x,label,m in self.scenarios:
                if x&k!=y:continue
                bucket=counts[(x>>i)&1]
                bucket[label]=bucket.get(label,0)+m
            return sum(sum(t.values())*(sum(t.values())**2-sum(v*v for v in t.values())) for t in counts)
        return min((i for i in range(self.n) if not k>>i&1),key=residual)

def transcript(planner,ask,budget=3,method='adaptive',seed=0):
    """ask(index) is the sole verifier interface. Every requested answer costs one."""
    if type(budget)!=int or not 0<=budget<=min(3,planner.n):raise ValueError('budget')
    if method not in ('adaptive','kg','entropy','positive','random','batch','ec2','two'):
        raise ValueError(method)
    k=y=0
    rng=Random(seed)
    batch=planner.batch(budget) if method=='batch' and budget else ()
    log=[]
    for step in range(budget+1):
        now,(mask,d)=planner.leaf(k,y)
        mass,pos=planner.stats(k,y)
        record=dict(step=step,drop=d,saved=mask)
        log.append(record)
        if step==budget:break
        available=[j for j in range(planner.n) if not k>>j&1]
        if method=='random':i=rng.choice(available)
        elif method=='batch':i=batch[step]
        elif method=='ec2':i=planner.ec2(k,y)
        elif method=='entropy':i=max(available,key=lambda j:pos[j]*(mass-pos[j]))
        elif method=='positive':i=max(available,key=lambda j:pos[j])
        else:
            h=min(budget-step,{'kg':1,'two':2,'adaptive':3}[method])
            i=planner.plan(k,y,h)[1]
        if i not in available:raise ArithmeticError('repeated query')
        answer=ask(i)
        if type(answer)!=bool:raise ValueError('verifier must return a boolean')
        record.update(query=i,answer=answer)
        k|=1<<i
        if answer:y|=1<<i
    return log
