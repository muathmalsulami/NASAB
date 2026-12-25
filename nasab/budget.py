"""One-world block optimization with a hard removal budget."""
from itertools import combinations
from time import perf_counter
from collections import defaultdict
from math import comb
from .core import audit,bits,require

def budget(p,max_cost,seconds=5,max_states=100000,max_options=50000,nominal_cap=None):
    require(len(p.worlds)==1 and p.min_groups==0,'budget requires one world without group floor')
    require(type(max_cost) is int and max_cost>=0,'max_cost')
    require(nominal_cap is None or type(nominal_cap) is int and nominal_cap>=0,'nominal_cap')
    require(type(seconds) in (int,float) and 0<=seconds<float('inf'),'seconds')
    require(all(type(x) is int and x>0 for x in [max_states,max_options]),'limits')
    require(set(p.classes)<=set(p.quotas) and all(a==b for a,b in p.quotas.values()),
            'budget requires exact quotas covering every class')
    start=perf_counter()
    info=dict(backend='budget',max_cost=max_cost,total_ticks=p.total,nominal_cap=nominal_cap,
              states=0,peak=1,pruned=0)
    def stop(reason):
        return dict(info,status='UNKNOWN',lower=0,reason=reason)
    def fail():
        return dict(info,status='INFEASIBLE',lower=None)
    if p.keep&p.exclude or sum(a for a,_ in p.quotas.values())!=p.n-p.k:
        return fail()
    blocks=list(dict.fromkeys(p.classes))
    if any(m==0 and p.quotas[c][0] for c,m in p.cm.items()):return fail()
    which={c:i for i,c in enumerate(blocks)}
    last=[[] for _ in blocks]
    future=[0]*len(blocks)
    atoms=p.atoms[0]
    for m,w in atoms:
        end=max(which[p.classes[j]] for j in bits(m))
        last[end].append((m,w))
    live=0
    for j in reversed(range(len(blocks))):
        future[j]=live
        for m,_ in last[j]:live|=m
    ranks={i:1<<(p.n-j-1) for j,i in enumerate(sorted(range(p.n),key=p.ids.__getitem__))}
    options=[]
    for c in blocks:
        m=p.cm[c]
        must=m&p.exclude
        free=list(bits(m&~(p.exclude|p.keep)))
        k=m.bit_count()-p.quotas[c][0]-must.bit_count()
        if not 0<=k<=len(free):return fail()
        if comb(len(free),k)>max_options:return stop('class_options')
        opts=[]
        for selection in combinations(free,k):
            if perf_counter()-start>=seconds:return stop('seconds')
            mask=must|sum(1<<i for i in selection)
            cost=sum(p.costs[i] for i in bits(mask))
            if cost<=max_cost:
                opts.append((mask,cost,sum(ranks[i] for i in bits(mask))))
        if not opts:return fail()
        options.append(opts)
    minimum=sum(min(x[1] for x in opts) for opts in options)
    # Bucket by live removal bits, then by cost. A label stores negative savings,
    # negative ID preference and a full mask for reconstruction.
    dp={0:{0:(0,0,0)}}
    for j,opts in enumerate(options):
        minimum-=min(x[1] for x in opts)
        nxt=defaultdict(dict)
        count=0
        for live,bucket in dp.items():
            for mask,cost,priority in opts:
                marked=live|mask
                gain=sum(w for m,w in last[j] if m&marked==m)
                target=marked&future[j]
                for used,(neg,rank,d) in bucket.items():
                    info['states']+=1
                    if perf_counter()-start>=seconds:return stop('seconds')
                    new=cost+used
                    if new+minimum>max_cost:continue
                    val=(neg-gain,rank-priority,d|mask)
                    if new not in nxt[target]:
                        count+=1
                        if count>max_states:return stop('state_limit')
                        nxt[target][new]=val
                    elif val<nxt[target][new]:
                        nxt[target][new]=val
        info['peak']=max(info['peak'],count)
        if not nxt:return fail()
        for bucket in nxt.values():
            best=1
            for cost in sorted(bucket):
                if bucket[cost][0]>=best:
                    del bucket[cost]
                    info['pruned']+=1
                else:best=bucket[cost][0]
        dp=nxt
    neg,cost,_,d=min((neg,cost,r,d) for cost,(neg,r,d) in dp[0].items())
    v=audit(p,d)
    if v is None or v[0]!=sum(w for _,w in atoms)+neg:
        raise ArithmeticError('unverified witness')
    value,actual,ids=p.key(d,v)
    if actual!=cost or actual>max_cost:raise ArithmeticError('budget mismatch')
    if nominal_cap is not None and value>nominal_cap:return fail()
    return dict(info,status='OPTIMAL',mask=d,worst=value,cost=actual,ticks=v,drop=ids,
                lower=value,gap=0)
