from bench26 import *
from nasab.near27 import Near
from nasab.motif27 import coherence
from prepare27 import raw,known
from confirm26 import freeze_next

def data27(j):
    with np.load(R/f'learn{26 if j<5 else 27}_{j}.npz') as d,np.load(R/f'aux27_{j}.npz') as b:
        assert np.array_equal(b['depth']==1,d['y'][1])
        return d['x'],b['x'],d['y'][0],b['depth'],b['group']

FOLDS=[0,1,2,3,5,6]
def fitting27(ids=FOLDS):
    return Near().fit(*(np.concatenate(a) for a in zip(*(data27(j) for j in ids))))
def dev():
    stats=[]
    for j in FOLDS:
        m=fitting27([k for k in FOLDS if k!=j])
        x,a,y,d,g=data27(j)
        for n,s in m.scores(x,a).items():
            stats.append(dict(fold=j,name=n,error=match(y,s,d==1,.35)['error'],
                              near=match(y,s,d==1,.35,d<=2)['error'],band=area(y,s,d==1)))
    write('dev27.csv',stats)
    for n in sorted({v['name'] for v in stats}):
        a=np.array([[v[k] for k in ('error','near','band')] for v in stats if v['name']==n])
        print(n,np.round(a.mean(0),5),np.round(a[:,0],3))
if __name__=='__main__':
    with threadpool_limits(1):dev()
