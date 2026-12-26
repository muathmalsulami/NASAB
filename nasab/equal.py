"""Equal-cost optimization for small exact-quota blocks, integer masks only."""
from itertools import combinations
from time import perf_counter
from math import comb
from .core import bits,require,audit
from collections import defaultdict

def options(p,max_options,deadline=None):
    require(len(p.worlds)==1 and p.min_groups==0,'one world, no group floor')
    require(set(p.classes)<=set(p.quotas) and all(a==b for a,b in p.quotas.values()),
            'need exact class quotas')
    if p.keep&p.exclude or sum(a for a,b in p.quotas.values())!=p.n-p.k:return []
    order={i:1<<(p.n-j-1) for j,i in enumerate(sorted(range(p.n),key=p.ids.__getitem__))}
    out=[]
    for label in sorted(p.quotas):
        mask=p.cm[label]
        forced=p.exclude&mask
        free=list(bits(mask&~(p.keep|forced)))
        k=mask.bit_count()-p.quotas[label][0]-forced.bit_count()
        if not 0<=k<=len(free):return []
        if comb(len(free),k)>max_options:return None
        opts=[]
        for sel in combinations(free,k):
            if deadline is not None and perf_counter() >= deadline:return None
            d=forced|sum(1<<i for i in sel)
            opts.append((sum(p.costs[i] for i in bits(d)),d,sum(order[i] for i in bits(d))))
        out.append((mask,opts))
    return out

def suffix(blocks,cap,limit,deadline=None):
    table=[{0}]
    for _,opts in reversed(blocks):
        costs=set()
        for c in set(x[0] for x in opts):
            for u in table[-1]:
                if deadline is not None and perf_counter() >= deadline:return None
                if c+u<=cap:costs.add(c+u)
                if len(costs)>limit:return None
        table.append(costs)
    return table[::-1]

def target(p):
    """Largest attainable cost up to the training line fraction k/n."""
    blocks=options(p,50000)
    require(bool(blocks),'no blocks or option limit')
    t=suffix(blocks,sum(p.costs)*p.k//p.n,100000)
    require(t is not None and t[0],'no attainable cost or state limit')
    return max(t[0])

def equal(p,exact_cost,seconds=5,max_states=100000,nominal_cap=None):
    require(type(exact_cost) is int and exact_cost>=0,'exact_cost')
    require(type(seconds) in (int,float) and 0<=seconds<float('inf'),'seconds')
    require(type(max_states) is int and max_states>0,'max_states')
    require(nominal_cap is None or type(nominal_cap) is int and nominal_cap>=0,'nominal_cap')
    start=perf_counter()
    info=dict(backend='equal',exact_cost=exact_cost,total_ticks=p.total,states=0,peak=1,nominal_cap=nominal_cap)
    def unknown(reason):return dict(info,status='UNKNOWN',lower=0,reason=reason)
    def fail():return dict(info,status='INFEASIBLE',lower=None)
    deadline=start+seconds
    if perf_counter()>=deadline:return unknown('time')
    blocks=options(p,50000,deadline)
    if blocks is None:return unknown('time' if perf_counter()>=deadline else 'option_limit')
    if not blocks:return fail()
    t=suffix(blocks,exact_cost,max_states,deadline)
    if t is None:return unknown('time' if perf_counter()>=deadline else 'suffix_limit')
    if exact_cost not in t[0]:return fail()
    at=[[] for _ in blocks]
    future=[0]*len(blocks)
    level={i:j for j,(m,_) in enumerate(blocks) for i in bits(m)}
    for m,w in p.atoms[0]:
        at[max(level[i] for i in bits(m))].append((m,w))
    live=0
    for j in reversed(range(len(blocks))):
        future[j]=live
        for m,w in at[j]:live|=m
    dp={0:{0:(0,0,0)}}
    for j,(_,choices) in enumerate(blocks):
        nxt=defaultdict(dict)
        size=0
        for live,bucket in dp.items():
            # Collapse options with identical cost and future consequences.
            unique={}
            for c,m,r in choices:
                if perf_counter()>=deadline:return unknown('time')
                active=live|m
                state=(c,active&future[j])
                reward=sum(w for mask,w in at[j] if active&mask==mask)
                entry=(-reward,-r,m)
                if state not in unique or entry<unique[state]:unique[state]=entry
            for (c,key),(neg,rank,m) in unique.items():
                if perf_counter()-start>=seconds:return unknown('time')
                for paid,(old,priority,path) in bucket.items():
                    if perf_counter()>=deadline:return unknown('time')
                    info['states']+=1
                    cost=paid+c
                    if exact_cost-cost not in t[j+1]:continue
                    val=(old+neg,priority+rank,path|m)
                    if cost not in nxt[key]:
                        size+=1
                        if size>max_states:return unknown('state_limit')
                        nxt[key][cost]=val
                    elif val<nxt[key][cost]:nxt[key][cost]=val
        info['peak']=max(info['peak'],size)
        dp=nxt
    neg,_,d=dp[0][exact_cost]
    vals=audit(p,d)
    if vals is None or vals[0]!=sum(w for m,w in p.atoms[0])+neg:
        raise ArithmeticError('interval audit')
    value,cost,ids=p.key(d,vals)
    if cost!=exact_cost:raise ArithmeticError('cost mismatch')
    if nominal_cap is not None and value>nominal_cap:return fail()
    return dict(info,status='OPTIMAL',ticks=vals,worst=value,lower=value,gap=0,mask=d,cost=cost,drop=ids)
