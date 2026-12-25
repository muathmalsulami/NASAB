from bench27 import *
from nasab.budget28 import BudgetRank,calibrated_cut,enrich
from functools import lru_cache

@lru_cache(maxsize=8)
def panel(i):
    with np.load(R/f'data28_{i}.npz') as d:return dict(d)

def fit28(mode,ids=FOLDS):
    return BudgetRank().fit(*(np.concatenate([panel(i)[k] for i in ids]) for k in (mode,'aux','good','owner')))

def develop():
    stats=[]
    for j in FOLDS:
        d=panel(j);y=d['good'];p=d['depth']==1
        folds=[i for i in FOLDS if i!=j]
        full=fit28('main',folds)
        for mode in ['main','half']:
            model=full if mode=='main' else fit28(mode,folds)
            pred=model.scores(d[mode],d['aux'])
            pred['prior27']=full.scores(d[mode],d['aux'])['matched']
            for n,s in pred.items():
                stats.append(dict(mode=mode,fold=j,name=n,error=match(y,s,p,.35)['error'],band=area(y,s,p)))
    write('dev28.csv',stats)
    for n in sorted(pred):
        print(n,np.round([np.mean([a[k] for a in stats if a['name']==n and a['mode']==m]) for k in ('error','band') for m in ('main','half')],5))
if __name__=='__main__':
    with threadpool_limits(1):develop()
