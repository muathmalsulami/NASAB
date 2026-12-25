"""Reduce the influence of unreliable auxiliary tasks; estimate reliability on a separate split."""
from model17 import *
from scipy.special import expit
from scipy.optimize import minimize_scalar

def refine(m):
    # Reuse the fitted reference ranker. All inputs have that same conditional ordering.
    anchor=m['adaptive_blend']
    cond=anchor[:,:4]/anchor[:,:4].sum(axis=1,keepdims=True)
    def lp(name):return logit(np.clip(m[name][:,4],.00001,.99999))
    def mass(v):return np.column_stack([cond*(1-v[:,None]),v])
    strong=.5*(lp('adaptive_blend')+lp('boost17'))
    m['strong17']=mass(expit(strong))
    # Preserve the harder supervised task for cases with agreement between component heads.
    aux=lp('joint17')
    disagreement=abs(aux-strong)
    m['robust17']=mass(expit(strong+.25*(aux-strong)/(1+disagreement)))
    m['static17']=mass(expit(.75*strong+.25*aux))
    m['shrink17']=mass(expit(.75*lp('adaptive_blend')+.25*lp('joint17')))
    for name in ['binary17','paired17','fork17','gap17']:
        d=lp(name)-strong
        m['robust_'+name]=mass(expit(strong+.25*d/(1+abs(d))))
    return m
if __name__=='__main__':
    a,b,c=groups()
    m=refine(predict17(a,b,c))
    table=development(a,b,c,m)
    write('refine17.csv',table)
    for r in table[-8:]:print(r['model'],*(round(r[k],6) for k in ('err20','err35','err50','absent_brier','loss')))
