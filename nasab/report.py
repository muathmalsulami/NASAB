"""Decision witnesses derived from raw evidence only."""
from collections import Counter

from .core import bits,audit,solve

def diagnose(p,cap):
    reasons=[]
    if p.keep&p.exclude:
        reasons.append(dict(conflict='keep_and_exclude',ids=[p.ids[i] for i in bits(p.keep&p.exclude)]))
    if p.exclude.bit_count()>p.k:
        reasons.append(dict(conflict='mandatory_exclusions_exceed_k'))
    if p.keep.bit_count()>p.n-p.k:
        reasons.append(dict(conflict='mandatory_keeps_exceed_retention'))
    if p.min_groups>min(p.n-p.k,sum(bool(m&~p.exclude) for m in p.gm.values())):
        reasons.append(dict(conflict='too_few_available_groups'))
    if not p.keep&p.exclude and p.exclude.bit_count()<=p.k<=p.n-p.keep.bit_count():
        for c,(lo,hi) in p.quotas.items():
            m=p.cm[c]
            free=p.all&~(p.keep|p.exclude)
            b=p.k-p.exclude.bit_count()
            available=(m&~p.exclude).bit_count()
            minimum=available-min(b,(m&free).bit_count())
            maximum=available-max(0,b-(free&~m).bit_count())
            if minimum>hi or maximum<lo:
                reasons.append(dict(conflict='retained_class',label=c,required=[lo,hi],
                                    possible_before_other_quotas=[minimum,maximum]))
    if cap is not None and sum(w for m,w in p.atoms[0] if m&p.keep)>cap:
        reasons.append(dict(conflict='mandatory_keeps_exceed_nominal_cap'))
    return reasons or [dict(conflict='joint_constraints',minimal_core=False)]

def report(p,backend='python',**kwargs):
    if backend=='equal':
        from .equal import equal
        result=equal(p,**kwargs)
    elif backend=='budget':
        from .budget import budget
        result=budget(p,**kwargs)
    elif backend=='frontier':
        from .frontier import frontier
        result=frontier(p,**kwargs)
    elif backend=='ordered':
        from .ordered import ordered
        result=ordered(p,**kwargs)
    elif backend=='python':
        result=dict(solve(p,**kwargs),backend='python')
    else:
        from .backends import optimize
        result=optimize(p,backend,**kwargs)
    result['scope']='observed intervals only, ancestry and unsearched time unresolved'
    result['before']=tuple(sum(w for m,w in world) for world in p.atoms)
    result['uncovered_before']=tuple(p.total-v for v in result['before'])
    if result['status']=='INFEASIBLE':
        result['conflicts']=diagnose(p,result['nominal_cap'])
        result['next']='Review removal budget or collect additional groups. No locks relaxed.'
    if 'mask' not in result:
        return result
    d=result['mask']
    if audit(p,d)!=result['ticks']:
        raise ArithmeticError('report inconsistent')
    result['mandatory_exclusions']=[p.ids[i] for i in bits(p.exclude)]
    result['retained_groups']=sum(bool(m&~d) for m in p.gm.values())
    counts = Counter(p.classes[i] for i in bits(p.all & ~d))
    result['retained_classes'] = {c: counts[c] for c in sorted(set(p.classes) | p.quotas.keys())}
    result['worlds']=[]
    for j,world in enumerate(p.atoms):
        saved=[dict(carriers=[p.ids[i] for i in bits(m)],ticks=w)
               for m,w in world if not m&~d]
        if sum(item['ticks'] for item in saved)!=result['before'][j]-result['ticks'][j]:
            raise ArithmeticError('saved ticks mismatch')
        result['worlds'].append(dict(index=j,fully_removed_carriers=saved,
                                      remaining_ticks=result['ticks'][j]))
    return result


