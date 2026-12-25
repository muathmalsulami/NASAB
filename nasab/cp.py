"""Optional CP-SAT primary-objective control on compiled atoms."""
from time import perf_counter
from .core import audit,bits,require

def cpsat(p,seconds=10):
    from ortools.sat.python import cp_model as cp
    start=perf_counter()
    require(p.total<2**55,'CP integer range')
    model=cp.CpModel()
    dropped=[model.new_bool_var('d'+str(i)) for i in range(p.n)]
    model.add(sum(dropped)==p.k)
    for i in bits(p.keep):
        model.add(dropped[i]==0)
    for i in bits(p.exclude):
        model.add(dropped[i]==1)
    for c,(lo,hi) in p.quotas.items():
        count=sum(1-dropped[i] for i,label in enumerate(p.classes) if label==c)
        model.add(count>=lo)
        model.add(count<=min(hi,p.n))
    if p.min_groups:
        flags=[]
        for m in p.gm.values():
            g=model.new_bool_var('')
            model.add_max_equality(g,[1-dropped[i] for i in bits(m)])
            flags.append(g)
        model.add(sum(flags)>=min(p.n+1,p.min_groups))
    # A tick is saved iff all carriers have been removed.
    t=model.new_int_var(0,p.total,'worst')
    saved={}
    for world in p.atoms:
        for mask,w in world:
            if mask not in saved:
                z=model.new_bool_var('')
                model.add_min_equality(z,[dropped[i] for i in bits(mask)])
                saved[mask]=z
        model.add(t>=sum(w*(1-saved[m]) for m,w in world))
    model.minimize(t)
    engine=cp.CpSolver()
    engine.parameters.num_search_workers=1
    engine.parameters.random_seed=1
    remaining=seconds-(perf_counter()-start)
    if remaining<=0:
        return 'UNKNOWN',None
    engine.parameters.max_time_in_seconds=remaining
    state=engine.solve(model)
    if state==cp.INFEASIBLE:
        return 'INFEASIBLE',None
    if state==cp.MODEL_INVALID:
        raise ValueError(model.validate())
    if state not in (cp.OPTIMAL,cp.FEASIBLE):
        return 'UNKNOWN',None
    mask=sum(1<<i for i,d in enumerate(dropped) if engine.value(d))
    v=audit(p,mask)
    if v is None or state==cp.OPTIMAL and max(v)!=engine.value(t):
        raise ArithmeticError('bad CP-SAT witness')
    return ('OPTIMAL' if state==cp.OPTIMAL else 'FEASIBLE'),max(v)
