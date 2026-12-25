from prepare29 import *
from nasab.anchor29 import Anchor
from functools import lru_cache

@lru_cache(maxsize=8)
def syncdata(j):return np.load(R/f'sync29_{j}.npy')
def design29(ids):
    x,h,a,y,d=[np.concatenate([panel(i)[k] for i in ids]) for k in ['main','half','aux','good','depth']]
    return x,h,a,np.concatenate([syncdata(i) for i in ids]),y,d==1
def fit29(ids=FOLDS):return Anchor().fit(*design29(ids))

def dev():
    stats=[]
    for j in FOLDS:
        model=fit29([i for i in FOLDS if i!=j])
        x,h,a,s,y,p=design29([j])
        for mode,z in [('main',x),('half',h)]:
            pred=model.scores(z,a,s)
            for n,b in pred.items():
                stats.append(dict(mode=mode,fold=j,name=n,error=match(y,b,p,.35)['error'],band=area(y,b,p)))
        print(j,flush=True)
    write('dev29.csv',stats)
    for n in pred:
        print(n,np.round([np.mean([a[k] for a in stats if a['name']==n and a['mode']==m]) for k in ('error','band') for m in ('main','half')],5))
if __name__=='__main__':
    with threadpool_limits(1):dev()
