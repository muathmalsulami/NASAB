"""Decision-level diagnostics for a fixed cost and one observed panel."""
from .persistence import weighted_problem
from .equal import equal
from .core import Problem, audit,require

def lexicographic(spec,primary,secondary,cost,seconds=2):
    # Secondary ranges from 0 to its total weight, so cannot offset one primary tick.
    scale=1+sum(secondary.values())
    require(all(type(x) is int and x>=0 for x in secondary.values()),'integer secondary weights')
    require(set(secondary)<=set(primary),'secondary must use observed masks')
    combined={m:w*scale+secondary.get(m,0) for m,w in primary.items()}
    answer=equal(weighted_problem(spec,combined),cost,seconds=seconds)
    if answer['status']!='OPTIMAL':
        return dict(status=answer['status'],reason=answer.get('reason'))
    d=answer['mask']
    value,second=divmod(answer['worst'],scale)
    if audit(Problem(**spec),d)!=(value,):
        raise ArithmeticError('observed primary discrepancy')
    return dict(status='OPTIMAL',mask=d,observed=value,secondary=second,drop=answer['drop'])

def ambiguity(spec,cost,seconds=2):
    """Largest lost protected mass among equally optimal decisions."""
    p=Problem(**spec)
    a=equal(p,cost,seconds=seconds)
    if a['status']!='OPTIMAL':return {'status':a['status']}
    d=a['mask']
    primary=dict(p.atoms[0])
    still={m:w for m,w in primary.items() if m&~d}
    alt=lexicographic(spec,primary,still,cost,seconds)
    if alt['status']!='OPTIMAL':return alt
    return dict(status='OPTIMAL',initial=d,alternative=alt['mask'],observed=a['worst'],
                changed_positions=2*(a['worst']-alt['secondary']))
