"""Optional native solvers for the same discrete problem. No automatic downloads."""
import math
from time import perf_counter
from .core import bits, audit, require

class Highs:
    def __init__(self):
        import highspy as hp
        self.hp=hp
        self.m=hp.Highs()
        for key,val in [('output_flag',False),('threads',1),('random_seed',1),
                        ('mip_rel_gap',0.0),('mip_abs_gap',0.0)]:
            if self.m.setOptionValue(key,val)!=hp.HighsStatus.kOk:
                raise RuntimeError(key)

    def var(self,upper,continuous=False):
        m=self.m
        if continuous:
            return m.addVariable(lb=0,ub=upper)
        return m.addIntegral(lb=0,ub=upper)

    def add(self,expr):
        self.m.addConstr(expr)

    def run(self,obj,budget):
        h=self.m
        if h.setOptionValue('time_limit',float(budget))!=self.hp.HighsStatus.kOk:
            raise RuntimeError('time_limit')
        h.minimize(obj)
        status=h.getModelStatus()
        kind=self.hp.HighsModelStatus
        if status==kind.kInfeasible:
            return 'INFEASIBLE'
        if status==kind.kOptimal:
            return 'OPTIMAL'
        if status!=kind.kTimeLimit:
            raise RuntimeError(str(status))
        return 'FEASIBLE' if h.getSolution().value_valid else 'UNKNOWN'

    def val(self,x):
        return self.m.val(x)

    def lower(self):
        return self.m.getInfo().mip_dual_bound

class Sat:
    def __init__(self):
        from ortools.sat.python import cp_model
        self.cp=cp_model
        self.m=cp_model.CpModel()
        self.s=cp_model.CpSolver()
        self.s.parameters.num_search_workers=1
        self.s.parameters.random_seed=1

    def var(self,upper,continuous=False):
        return self.m.new_int_var(0,upper,'')

    def add(self,expr):
        self.m.add(expr)

    def run(self,obj,budget):
        self.m.minimize(obj)
        self.s.parameters.max_time_in_seconds=budget
        state=self.s.solve(self.m)
        if state==self.cp.MODEL_INVALID:
            raise ValueError(self.m.validate())
        return {self.cp.INFEASIBLE:'INFEASIBLE',self.cp.OPTIMAL:'OPTIMAL',
                self.cp.FEASIBLE:'FEASIBLE',self.cp.UNKNOWN:'UNKNOWN'}[state]

    def val(self,x):
        return self.s.value(x)

    def lower(self):
        return self.s.best_objective_bound

def optimize(p,backend,seconds=5.0,nominal_cap=None,primary_only=False):
    """Solve sequentially, retaining audited witnesses between stages."""
    require(backend in ('highs','cp'),'backend')
    require(type(seconds) in (int,float) and 0<=seconds<float('inf'),'seconds')
    require(nominal_cap is None or type(nominal_cap) is int and nominal_cap>=0,'nominal_cap')
    require(max(p.total,sum(p.costs),p.n)<2**40,'native solver range, use python')
    result=dict(backend=backend,total_ticks=p.total,nominal_cap=nominal_cap,
                status='UNKNOWN',lower=0,proved=[],goal='primary' if primary_only else 'full')
    if not seconds:
        return result
    start=perf_counter()
    h=(Highs if backend=='highs' else Sat)()
    d=[h.var(1) for _ in p.ids]
    t=h.var(p.total)
    h.add(sum(d)==p.k)
    for i in bits(p.keep):
        h.add(d[i]==0)
    for i in bits(p.exclude):
        h.add(d[i]==1)
    def infeasible():
        if 'mask' in result:
            raise ArithmeticError('lost a certified feasible assignment')
        return dict(result,status='INFEASIBLE',lower=None)
    for c,(lo,hi) in p.quotas.items():
        m=p.cm[c]
        size=m.bit_count()
        if lo>size:
            return infeasible()
        if m:
            retained=size-sum(d[i] for i in bits(m))
            h.add(retained>=lo)
            h.add(retained<=min(size,hi))
    if p.min_groups:
        if p.min_groups>len(p.gm):
            return infeasible()
        flags=[]
        for m in p.gm.values():
            g=h.var(1,continuous=True)
            h.add(g<=sum(1-d[i] for i in bits(m)))
            flags.append(g)
        h.add(sum(flags)>=p.min_groups)
    # Only savings can improve the epigraph. A saved atom requires every carrier.
    saved={}
    for j,world in enumerate(p.atoms):
        expr=0*t
        for m,w in world:
            if m&p.keep or (m|p.exclude).bit_count()>p.k:
                expr+=w
                continue
            mask=m&~p.exclude
            if not mask:
                continue
            if mask not in saved:
                if mask.bit_count()==1:
                    saved[mask]=d[mask.bit_length()-1]
                else:
                    z=h.var(1,continuous=True)
                    for i in bits(mask):
                        h.add(z<=d[i])
                    saved[mask]=z
            expr+=w*(1-saved[mask])
        h.add(t>=expr)
        if j==0 and nominal_cap is not None:
            h.add(expr<=min(p.total,nominal_cap))
    stages=[('worst',t)]
    if not primary_only:
        if len(set(p.costs))>1:
            stages.append(('cost',sum(c*x for c,x in zip(p.costs,d))))
        # Prefer early sorted IDs in the removal set. Bound coefficient sizes.
        order=sorted(bits(p.all&~(p.keep|p.exclude)),key=p.ids.__getitem__)
        for j in range(0,len(order),16):
            part=order[j:j+16]
            stages.append(('id'+str(j),sum((1-d[i])*(1<<r) for r,i in enumerate(reversed(part)))))
    best=None
    for stage,obj in stages:
        left=seconds-(perf_counter()-start)
        if left<=0:
            break
        state=h.run(obj,left)
        if state=='INFEASIBLE':
            return infeasible()
        if state=='UNKNOWN':
            break
        values=[h.val(x) for x in d]
        if any(not math.isfinite(v) or min(abs(v),abs(1-v))>1e-5 for v in values):
            raise ArithmeticError('non-binary incumbent')
        mask=sum(1<<i for i,v in enumerate(values) if v>0.5)
        ticks=audit(p,mask)
        if ticks is None or nominal_cap is not None and ticks[0]>nominal_cap:
            raise ArithmeticError('raw interval or policy verification failed')
        key=p.key(mask,ticks)
        if stage=='worst':
            lower=h.lower()
            if math.isfinite(lower):
                result['lower']=max(0,math.floor(lower+1e-6))
            if result['lower']>key[0]:
                raise ArithmeticError('invalid bound')
        if best is None or key<best:
            best=key
            result.update(mask=mask,ticks=ticks,worst=key[0],cost=key[1],drop=key[2],
                          status='FEASIBLE')
        if state!='OPTIMAL':
            break
        if stage=='worst':
            expected=key[0]
            result['lower']=expected
        elif stage=='cost':
            expected=key[1]
        else:
            offset=int(stage[2:])
            expected=sum(1<<r for r,i in enumerate(reversed(order[offset:offset+16]))
                         if not mask&(1<<i))
        if abs(h.val(obj)-expected)>1e-5 or key[:2]!=best[:2] or (stage==stages[-1][0] and key!=best):
            raise ArithmeticError(f'inconsistent stage optimum {stage} {backend} {key} {best} {expected} {h.val(obj)}')
        result['proved'].append(stage)
        if stage!=stages[-1][0]:
            h.add(obj==expected)
    else:
        result['status']='PRIMARY_OPTIMAL' if primary_only else 'OPTIMAL'
    if best is not None:
        result['gap']=result['worst']-result['lower']
    return result


