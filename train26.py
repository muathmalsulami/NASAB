from signal26 import *
from nasab.precision26 import Ranker
from metrics17 import match
from nasab.band19 import area

def historical():
    a=[]
    for j,rows in enumerate(previous()):
        d=np.load(R/f'learn26_{j}.npz')
        assert np.array_equal(d['y'],targets(rows))
        a.append((d['x'],*d['y'],np.array([r['commit'] for r in rows])))
    return a

def train(folds):
    return Ranker().fit(*(np.concatenate(v) for v in zip(*folds)))

def develop():
    folds=historical()
    records=[]
    for j,(x,y,p,_) in enumerate(folds):
        model=train(folds[:j]+folds[j+1:])
        for n,z in model.scores(x).items():
            records.append(dict(fold=j,name=n,error=match(y,z,p,.35)['error'],area=area(y,z,p)))
    write('dev26.csv',records)
    for n in sorted({r['name'] for r in records}):
        e=[r['error'] for r in records if r['name']==n]
        print(n,np.round([*e,np.mean(e)],4))
if __name__=='__main__':
    with threadpool_limits(1):develop()
