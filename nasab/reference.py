"""Comparator suite. HiGHS is optional and imported only on request."""
from itertools import combinations
from time import perf_counter
from .core import bits, loss, audit, require

def highs(p,seconds=10):
    """Independently reconstruct elementary cells. Primary optimum only."""
    import highspy as hp
    start = perf_counter()
    require(p.total < 2**48,'reference numeric range')
    h = hp.Highs()
    for option,value in [('output_flag',False),('threads',1),('random_seed',1),
                         ('mip_rel_gap',0.0),('mip_abs_gap',0.0)]:
        if h.setOptionValue(option,value)!=hp.HighsStatus.kOk:
            raise RuntimeError(option)
    x = [h.addBinary() for _ in p.ids]  # retained
    t = h.addVariable(lb=0,ub=p.total)
    h.addConstr(sum(x)==p.n-p.k)
    for i in bits(p.keep):
        h.addConstr(x[i]==1)
    for i in bits(p.exclude):
        h.addConstr(x[i]==0)
    for c,(lo,hi) in p.quotas.items():
        s = sum((x[i] for i,label in enumerate(p.classes) if label==c),0*t)
        h.addConstr(s>=lo)
        h.addConstr(s<=hi)
    if p.min_groups:
        flags = []
        for g in sorted(set(p.groups)):
            flag = h.addBinary()
            h.addConstr(flag<=sum(x[i] for i,label in enumerate(p.groups) if label==g))
            flags.append(flag)
        h.addConstr(sum(flags)>=p.min_groups)
    shared = {}
    for rows in p.worlds:
        exposure = 0*t
        for e in range(len(p.durations)):
            cuts = sorted({a for _,j,l,r in rows if e==j for a in (l,r)})
            for a,b in zip(cuts,cuts[1:]):
                ids = tuple(sorted({i for i,j,l,r in rows if j==e and l<=a and r>=b}))
                if not ids:
                    continue
                if ids not in shared:
                    z = h.addVariable(lb=0,ub=1)
                    for i in ids:
                        h.addConstr(z>=x[i])
                    shared[ids] = z
                exposure += (b-a)*shared[ids]
        h.addConstr(t>=exposure)
    remaining = seconds-(perf_counter()-start)
    if remaining<=0:
        return 'UNKNOWN',None
    h.setOptionValue('time_limit',remaining)
    h.minimize(t)
    status = h.getModelStatus()
    if status==hp.HighsModelStatus.kInfeasible:
        return 'INFEASIBLE',None
    if not h.getSolution().value_valid:
        return 'UNKNOWN',None
    d = sum(1<<i for i,v in enumerate(x) if h.val(v)<0.5)
    v = audit(p,d)
    if v is None:
        raise ArithmeticError('invalid HiGHS decision')
    if status==hp.HighsModelStatus.kOptimal:
        if abs(max(v)-h.val(t))>1e-5:
            raise ArithmeticError('invalid objective')
        return 'OPTIMAL',max(v)
    return 'FEASIBLE',max(v)

def enumerate_controls(p):
    """Exact controls, sharing one enumeration. No hidden world input."""
    ans = {}
    for items in combinations(range(p.n),p.k):
        d = sum(1<<i for i in items)
        if d&p.keep or p.exclude&~d or not p.possible(d,0):
            continue
        v = loss(p.atoms,d)
        additive = max(sum(w*(m&~d).bit_count() for m,w in world) for world in p.atoms)
        for name,z in [('nominal',v[0]),('mean',sum(v)),('additive',additive),
                       ('minimax',max(v))]:
            key = (p.key(d,(z,)),d)
            if name not in ans or key<ans[name]:
                ans[name] = key
    return {k:v[1] for k,v in ans.items()}

def greedy(p,swaps=0,seconds=10):
    """One-at-a-time removal, then best strict improvement with 1 or 2 exchanges."""
    start = perf_counter()
    def score(d):
        return p.key(d,loss(p.atoms,d))
    d = p.exclude
    if d&p.keep or not p.possible(d,p.all&~(p.keep|d)):
        return None
    while d.bit_count()<p.k:
        free = p.all&~(p.keep|d)
        moves = [d|(1<<i) for i in bits(free)
                 if p.possible(d|(1<<i),free^(1<<i))]
        if not moves or perf_counter()-start>=seconds:
            return None
        d = min(moves,key=score)
    while swaps:
        win = (score(d),d)
        for r in range(1,swaps+1):
            for out in combinations(bits(d&~p.exclude),r):
                base = d^sum(1<<i for i in out)
                for add in combinations(bits(p.all&~(p.keep|d)),r):
                    if perf_counter()-start>=seconds:
                        return d
                    candidate = base|sum(1<<i for i in add)
                    if p.possible(candidate,0):
                        win = min(win,(score(candidate),candidate))
        if win[1]==d:
            break
        d = win[1]
    if audit(p,d) is None:
        raise ArithmeticError('invalid greedy')
    return d
