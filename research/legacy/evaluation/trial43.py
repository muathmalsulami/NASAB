from dev40 import *
def panel(tags,ver='partial43'):
    a=[]
    for t in tags:
        with np.load(R/f'graphs41_{t}.npz') as z,np.load(R/f'{ver}_{t}.npz') as h:
            assert np.array_equal(z['verify'],h['digest'])
            a.append((z['x'],h['x'],z['y'],z['d'],z['trees'],z['spent']))
    return tuple(map(np.concatenate,zip(*a)))
def scores(u,y,d,v):
    sc=StandardScaler().fit(u)
    u=sc.transform(u).clip(-4,4);v=sc.transform(v).clip(-4,4)
    def lr(mask):return LogisticRegression(C=.002,max_iter=500).fit(u[mask],y[mask]).decision_function(v)
    a=lr(d>0)
    c=-logsumexp([-lr((d==1)|(d==j)) for j in (2,3,4)],axis=0)
    g=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(u,label=y.astype(int)),num_boost_round=115).predict(v,raw_score=True,num_threads=1)
    return a,c,g,.55*a+.25*c+.2*g
def test(ver):
    x,h,y,d,_,_=panel(TRAIN,ver)
    v,k,a,b,z,spent=panel(VALID,ver)
    for n,m in [(0,0),(h.shape[1],k.shape[1])]:
        s=scores(np.c_[x,h[:,:n]],y,d,np.c_[v,k[:,:m]])
        print(n,[metric(a,b,p) for p in s],flush=True)
        ix=np.argsort(-s[-1])
        sel=ix[:1+np.argmax(np.cumsum(a[ix])>=.35*sum(b==1))]
        for j in (1,2,3):
            ids=sel[b[sel]==j]
            print(j,len(ids),np.percentile(z[ids,0],[0,25,50,75,95]),np.mean(spent[ids]==0),np.mean(z[ids,0]==0))
if __name__=='__main__':
    with threadpool_limits(1):test(sys.argv[1] if len(sys.argv)>1 else 'partial43')
