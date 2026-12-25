from data15 import *
from nasab.posterior15 import *
from develop13 import report,write,mean

def evaluate(t,p,cost=5):
    if p.shape!=(len(t),5) or not np.isfinite(p).all() or p.min()<0 or not np.allclose(p.sum(axis=1),1):raise ValueError('invalid probabilities')
    y=target(t)
    guess=p[:,:4].argmax(axis=1)
    choose=(1-p[:,4])>cost*(1-p[np.arange(len(t)),guess])
    ids=[r['ids'][j] for r,j in zip(t,guess)]
    stats,per=report(t,ids,choose,cost)
    names=np.array([r['repo'] for r in t])
    columns={'nll':nll(y,p),'brier':np.square(np.eye(5)[y]-p).sum(axis=1),
             'absent_brier':np.square((y==4)-p[:,4]),'top1':(p.argmax(axis=1)==y).astype(float)}
    by={n:{key:float(vals[names==n].mean()) for key,vals in columns.items()} for n in per}
    metrics={k:mean(z[k] for z in by.values()) for k in columns}
    if not stats['issued']:stats['error']=''
    return {**metrics,**stats},by,per,ids,choose

if __name__=='__main__':
    a,b,c=datasets()
    print([len(z) for z in (a,b,c)])
    rows=[]
    for m,p in predicted(a,b,c):
        r=evaluate(c,p)[0]
        rows.append(dict(method=m,**r))
        print(m,*(round(float(r[k]),4) for k in ['nll','brier','absent_brier','loss','issued','wrong','recall']))
    write('pilot15.csv',rows)
