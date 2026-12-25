"""Exact DP for one world with consecutive carrier sets in input order."""
from time import perf_counter
from .core import audit,require

def ordered(p,seconds=None,nominal_cap=None):
    require(len(p.worlds)==1 and not p.quotas and not p.min_groups,
            'ordered requires one world, no quotas and no group floor')
    require(nominal_cap is None or type(nominal_cap) is int and nominal_cap>=0,'cap')
    require(seconds is None or type(seconds) in (float,int) and 0<=seconds<float('inf'),'seconds')
    start=perf_counter()
    atoms=p.atoms[0]
    weighted=[[] for _ in p.ids]
    width=1
    for m,w in atoms:
        length=m.bit_count()
        require(m==(1<<length)-1 << (m.bit_length()-length),'nonconsecutive carrier set')
        if length<=p.k:
            weighted[m.bit_length()-1].append((length,w))
            width=max(width,length)
    result=dict(backend='ordered',nominal_cap=nominal_cap,total_ticks=p.total,
                width=width,states=0)
    # Minimize (-saved, cost, -priority). Larger priority prefers earlier IDs.
    priority={i:1<<(p.n-1-r) for r,i in enumerate(sorted(range(p.n),key=p.ids.__getitem__))}
    dp={(0,0):(0,0,0,0)}
    for i,events in enumerate(weighted):
        gain=[0]*(width+1)
        for size,w in events:
            gain[size]+=w
        for j in range(1,width+1):
            gain[j]+=gain[j-1]
        nxt={}
        for (k,tail),entry in dp.items():
            result['states']+=1
            if seconds is not None and perf_counter()-start>=seconds:
                return dict(result,status='UNKNOWN',lower=0)
            bit=1<<i
            if not p.exclude&bit and k+p.n-i-1>=p.k:
                state=(k,0)
                if state not in nxt or entry<nxt[state]:
                    nxt[state]=entry
            if not p.keep&bit and k<p.k:
                a,c,rank,d=entry
                value=(a-gain[tail+1],c+p.costs[i],rank-priority[i],d|bit)
                state=(k+1,min(width-1,tail+1))
                if state not in nxt or value<nxt[state]:
                    nxt[state]=value
        dp=nxt
    if not dp:
        return dict(result,status='INFEASIBLE',lower=None)
    neg,c,_,d=min(dp.values())
    ticks=audit(p,d)
    if ticks is None or ticks[0]!=sum(w for _,w in atoms)+neg:
        raise ArithmeticError('DP certificate invalid')
    if nominal_cap is not None and ticks[0]>nominal_cap:
        return dict(result,status='INFEASIBLE',lower=None)
    v,cost,ids=p.key(d,ticks)
    return dict(result,status='OPTIMAL',mask=d,drop=ids,worst=v,cost=cost,
                ticks=ticks,lower=v,gap=0)
