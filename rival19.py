"""Use the fixed candidate's score and its separation from competitors, never reselect."""
from model19 import *
from nasab.posterior15 import base_scores
def add_rivals(raw,z,a,b,c):
    rows=b+c
    pos=np.array([r['ids'].index(candidate(r)) for r in rows])
    mask=np.eye(4)[pos].astype(bool)
    k=len(b)
    y,t=labels(b,list(map(candidate,b)))
    cols=[]
    for name,p in base_scores(a,rows).items():
        if name=='average':continue
        v=logit(np.clip(p,.0001,.9999))
        best=v[mask]
        runner=np.where(mask,-np.inf,v).max(axis=1)
        cols.extend([best,best-runner])
    u=np.column_stack(cols)
    u=np.clip(StandardScaler().fit(u[:k]).transform(u),-5,5)
    aug=np.column_stack([z,u])
    anchor=np.r_[np.full(z.shape[1],.6/z.shape[1]),np.tile([.1,1/30],3)]
    raw['rival_mean']=aug@anchor
    raw['rival_band']=aug@optimize(aug[:k],y,t,anchor,.25,.35)
    raw['rival_wide']=aug@optimize(aug[:k],y,t,anchor,.25,.35,.05,.8)
    raw['rival_center']=aug@optimize(aug[:k],y,t,anchor,.25,.35,.34,.36)
    raw['rival_logistic']=LogisticRegression(C=.1,max_iter=800).fit(aug[:k],y).decision_function(aug)
    raw['rival_shrink']=.5*(raw['rival_band']+raw['rival_mean'])

def trial(job):
    i,a,b,c=job
    masked=list(map(anonymous,c))
    raw,z,*_=score19(a,b,masked)
    add_rivals(raw,z,a,b,masked)
    y,t=labels(c,list(map(candidate,c)))
    return [dict(model=m,fold=i,area=area(y,s[len(b):],t)) for m,s in raw.items() if m.startswith('rival')]
if __name__=='__main__':
    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(3) as pool:
        table=[r for part in pool.map(trial,[(i,*f) for i,f in enumerate(folds())]) for r in part]
    write('rival19.csv',table)
    for m in dict.fromkeys(z['model'] for z in table):
        vs=[z['area'] for z in table if z['model']==m]
        print(m,np.round(vs,4),round(np.mean(vs),6))
