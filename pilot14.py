from cycle13 import *
from nasab.evolve14 import fit,blind,evidence
from extract14 import samples
def evidence_rows(grp):
    rows=samples(grp)
    aux=load(R/(grp+'14features.json'))
    for r,v in zip(rows,aux,strict=True):
        if v['check']!=sha(str(r['digests']).encode()):raise ValueError('join')
        r.update(v)
    return rows

def trials(a,b,c,costs,modes=('base','ast','history','both','geometry')):
    for mode in modes:
        pred,gap,probs=fit(a,b+c,mode)
        k=len(b)
        for estimator,p in probs.items():
            s=np.where(gap>1e-10,safety(p),0)
            for cost in costs:
                t,ok=choose(b,pred[:k],s[:k],cost)
                for label,cutoff in [('direct',cost+1e-12),('cal',t)]:
                    accepted=s[k:]>=cutoff
                    stats,per=report(c,pred[k:],accepted,cost)
                    yield dict(model=mode+'_'+estimator+'_'+label,cost=cost,threshold=cutoff,feasible=ok if label=='cal' else '',**stats),per,pred[k:],accepted,s[k:]
if __name__=='__main__':
    data=split(evidence_rows('dev'))
    table=[r for r,*_ in trials(*data,[5])]
    write('pilot14.csv',table)
    for r in sorted(table,key=lambda r:r['loss'])[:10]:print(r['model'],r['loss'],r['issued'],r['wrong'],r['recall'])
