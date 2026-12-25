"""Unordered package evidence. Ignore file names and require a one-to-one assignment."""
from itertools import permutations
from .open09 import comparison,features

def combine(q,v):
    s=comparison(q,v)
    s['smooth']=(s['frequency']*s['normalized'])**.5
    # A narrow text normalization keeps comments and documentation as version evidence.
    from .open09 import PREFIX
    s['text']=float(PREFIX.sub('',q['code'])==PREFIX.sub('',v['code']))
    s['joint']=.45*s['nasab']+.40*s['frequency']+.15*s['text']
    return s

def bundle_scores(q,bank,left,right):
    scores={}
    for k,v in bank.items():
        main=combine(q,v)
        total=len(left)
        if max(total,len(right[k]))>2:raise ValueError('at most two support files')
        pairs=[[combine(a,b) for b in right[k]] for a in left]
        result={}
        for m in ('smooth','joint','frequency','canon','text','token','ast','funcs','normalized'):
            # Missing support carries no positive evidence. Use only the observed query's files.
            side=max(sum(pairs[i][j][m] for i,j in enumerate(p) if j<len(right[k]))
                     for p in permutations(range(max(total,len(right[k]))),total))
            result[m]=(main[m]*2+side)/(2+total)
        scores[k]=result
    out={}
    for m in next(iter(scores.values())):
        order=sorted(scores,key=lambda k:(-scores[k][m],k))
        best=scores[order[0]][m]
        tied=[k for k in order if scores[k][m]==best]
        if m in ('smooth','joint'):
            out['nasab' if m=='smooth' else 'strict']=(best,tied if len(tied)<=3 else [])
        else:
            out['bundle_'+m]=(best,tied[:3])
    return out
def bundle(q,bank,left,right):
    plans=bundle_scores(q,bank,left,right)
    return {m:{name:(score,[(k,name) for k in order if name in bank[k]['units']]) for name in q['units']}
            for m,(score,order) in plans.items()}
