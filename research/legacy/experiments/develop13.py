from fetch09 import Path,sha,sys,load,save
from nasab.multi13 import *
from statistics import mean
from collections import Counter
from bench12 import write
R=Path('results')
def split(rows):
    names=sorted(set(r['repo'] for r in rows),key=lambda s:sha(('dev13/'+s).encode()))
    return [[r for r in rows if r['repo'] in group] for group in [names[:40],names[40:58],names[58:]]]
def report(data,pred,a,c):
    truth=np.array([r['truth']==k for r,k in zip(data,pred)])
    present=np.array([r['truth'] is not None for r in data])
    names=np.array([r['repo'] for r in data])
    loss=np.where(a,c*(~truth),present)
    per={n:float(loss[names==n].mean()) for n in sorted(set(names))}
    return dict(loss=mean(per.values()),issued=int(sum(a)),wrong=int(sum(a&~truth)),
                recall=sum(a&truth)/sum(present),error=sum(a&~truth)/max(1,sum(a)),
                missing_false=sum(a&~present)/sum(~present)),per
def comparisons(train,cal,evaluation,costs):
    for mode in ['single','mean','contrast','joint']:
        pred,gap,p=fit_scores(train,cal+evaluation,mode)
        for name,v in p.items():
            score=np.where(gap>1e-10,safety(v),0.)
            k=len(cal)
            for c in costs:
                threshold,ok=choose(cal,pred[:k],score[:k],c)
                for policy,t in [('cal',threshold),('direct',c+1e-12)]:
                    a=score[k:]>=t
                    stats,per=report(evaluation,pred[k:],a,c)
                    yield dict(model=mode+'_'+name+'_'+policy,cost=c,threshold=t,feasible=ok if policy=='cal' else '',**stats),per,pred[k:],a,score[k:]
if __name__=='__main__':
    groups=split(load(R/'dev13.json'))
    print(list(map(len,groups)))
    table=[r for r,*_ in comparisons(*groups,[5])]
    write('iterations13.csv',table)
    for r in sorted(table,key=lambda x:x['loss'])[:9]:print(r)
