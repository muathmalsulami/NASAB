"""Evaluate development candidates, including frozen 1.2 architecture retrained on co-edits."""
from develop13 import *
from bench12 import train as old_train
MODES=('single','mean','contrast','joint','sites','sites_full','context_mean','context')
def dataset(which):
    rows=load(R/(which+'13.json'))
    context=load(R/(which+'Context13.json'))
    for r,t in zip(rows,context,strict=True):
        if t['commit']!=r['commit'] or r['ids']!=t['ids']:raise ValueError('join')
        r.update(t)
        r['base']=r['log_bytes']+sum(r['lengths'])+11*2048
        r['total']=r['base']+r['listing']+sum(x['bytes'] for x in r['context'])
    return rows
def grid(train,cal,test,cs,modes=MODES):
    for mode in modes:
        ids,gap,models=fit_scores(train,cal+test,mode)
        k=len(cal)
        if mode in ('mean','single'):
            data=train+cal+test
            ii,x,_=zip(*(features(r,mode) for r in data))
            targets=[r['ids'][j] for j,r in zip(ii,data)]
            freq=Counter(r['repo'] for r in data)
            y=np.asarray([2 if r['truth'] is None else int(r['truth']!=t) for r,t in zip(data,targets)])
            w=np.asarray([1/freq[r['repo']] for r in data])
            sp=np.array(['fit']*len(train)+['cal']*k+['test']*len(test))
            models['v12']=old_train(np.asarray(x),y,sp,w)['nasab12'][len(train):]
        for estimator,p in models.items():
            s=np.where(gap>1e-10,safety(p),0.)
            for c in cs:
                choices=[('direct',c+1e-12,'')]
                if estimator!='v12':
                    t,ok=choose(cal,ids[:k],s[:k],c)
                    choices.append(('cal',t,ok))
                for label,threshold,ok in choices:
                    accepted=s[k:]>=threshold
                    stats,per=report(test,ids[k:],accepted,c)
                    yield dict(model=mode+'_'+estimator+'_'+label,cost=c,threshold=threshold,feasible=ok,**stats),per,ids[k:],accepted,s[k:]
if __name__=='__main__':
    table=[r for r,*_ in grid(*split(dataset('dev')),[5])]
    write('cycle13.csv',table)
    for r in sorted(table,key=lambda r:r['loss'])[:8]:print(r['model'],r['loss'],r['issued'],r['wrong'],r['recall'])
