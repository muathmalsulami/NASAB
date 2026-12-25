"""Exact one-world optimizer using only decisions still needed by future atoms."""
from time import perf_counter
from .core import require,audit,bits

def frontier(p,seconds=None,nominal_cap=None,max_states=150000):
    require(len(p.worlds)==1 and not p.min_groups,'one world and no group floor required')
    require(seconds is None or type(seconds) in (int,float) and 0<=seconds<float('inf'),'invalid seconds')
    require(nominal_cap is None or type(nominal_cap) is int and nominal_cap>=0,'invalid cap')
    require(type(max_states) is int and max_states>0,'invalid state limit')
    start=perf_counter()
    info=dict(backend='frontier',nominal_cap=nominal_cap,total_ticks=p.total,
              states=0,peak_states=1,width=0)
    def failed():
        return dict(info,status='INFEASIBLE',lower=None)
    if p.keep&p.exclude or p.exclude.bit_count()>p.k or p.n-p.keep.bit_count()<p.k:
        return failed()
    # One active class counter suffices because constrained classes are contiguous.
    for label,m in p.cm.items():
        if not m and p.quotas[label][0]:
            return failed()
        if m:
            require(m==((1<<m.bit_count())-1)<<(m.bit_length()-m.bit_count()),
                    'constrained classes must be contiguous in input order')
    ends=[[] for _ in p.ids]
    last=list(range(p.n))
    for m,w in p.atoms[0]:
        if m&p.keep or (m|p.exclude).bit_count()>p.k:
            continue
        end=m.bit_length()-1
        ends[end].append((m,w))
        for j in bits(m):
            last[j]=max(last[j],end)
    expire=[0]*p.n
    for j,end in enumerate(last):
        expire[end]|=1<<j
    rank={j:1<<(p.n-r-1) for r,j in enumerate(sorted(range(p.n),key=p.ids.__getitem__))}
    # (removals, live dropped bits, retained in open class) -> best prefix
    dp={(0,0,0):(0,0,0,0)}
    active=0
    for i,label in enumerate(p.classes):
        bit=1<<i
        active=(active|bit)&~expire[i]
        info['width']=max(info['width'],active.bit_count())
        close=i+1==p.n or p.classes[i+1]!=label
        quota=p.quotas.get(label)
        remain=(p.cm[label]>> (i+1)).bit_count() if quota else 0
        nxt={}
        for (k,live,cnt),entry in dp.items():
            info['states']+=1
            if seconds is not None and perf_counter()-start>=seconds:
                return dict(info,status='UNKNOWN',lower=0,reason='seconds')
            for drop in (0,1):
                if bit&(p.keep if drop else p.exclude):
                    continue
                new=k+drop
                if not new<=p.k<=new+p.n-1-i:
                    continue
                num=cnt+1-drop if quota else 0
                if quota and (num>quota[1] or num+remain<quota[0]):
                    continue
                marked=live|(bit if drop else 0)
                key=(new,marked&active,0 if close else num)
                val=entry
                if drop:
                    gain=sum(w for m,w in ends[i] if m&marked==m)
                    a,b,c,d=entry
                    val=(a-gain,b+p.costs[i],c-rank[i],d|bit)
                if key not in nxt or val<nxt[key]:
                    nxt[key]=val
                if len(nxt)>max_states:
                    return dict(info,status='UNKNOWN',lower=0,reason='state_limit')
        dp=nxt
        if not dp:return failed()
        info['peak_states']=max(info['peak_states'],len(dp))
    neg,c,_,mask=min(dp.values())
    ticks=audit(p,mask)
    if ticks is None or ticks[0]!=sum(w for _,w in p.atoms[0])+neg:
        raise ArithmeticError('raw interval verification')
    if nominal_cap is not None and ticks[0]>nominal_cap:return failed()
    val,cost,ids=p.key(mask,ticks)
    return dict(info,status='OPTIMAL',mask=mask,ticks=ticks,worst=val,cost=cost,
                drop=ids,lower=val,gap=0)
