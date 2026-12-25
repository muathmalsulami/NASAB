from prepare35 import *
import learn33
from functools import lru_cache
DEV=('32','32b','33')
TRAIN=tuple(FOLDS)+EXTRA
def assemble(r,tag,x,rate):
    v,c=acquire(r,tag,rate,x[:,0])
    with np.load(R/f'history35_{tag}.npz') as data:
        assert data['digest'].tolist()==[sha(str(a['digests']).encode()) for a in r]
        z=data['x']
    z[v[:,0]!=0]=0
    return np.c_[x,v,z],c

@lru_cache(None)
def dataset35(tag,rate=.12):
    if isinstance(tag,int):
        r=learn33.groups[tag]
        x=learn33.fold(tag)[0][:,:330]
    else:
        r=hold30(tag)
        x=np.load(R/f'primary{tag}.npy')
    a,_=assemble(r,tag,x,rate)
    y,p=targets(r)
    return a,y,labels(r)

def merge35(tags,rate=.12):
    return tuple(map(np.concatenate,zip(*(dataset35(tag,rate) for tag in tags))))

class Rank35:
    def fit(self,tags,full=False):
        x,y,d=merge35(tags)
        self.scale=StandardScaler().fit(x)
        t=self.scale.transform(x).clip(-4,4)
        self.lr={}
        for n,k,C,w in [('anchor',414,.002,1),('history',None,.002,1),('near',None,.001,3),('ridge',None,.0006,1)]:
            self.lr[n]=k,LogisticRegression(C=C,max_iter=500).fit(t[:,:k],y,sample_weight=1+(w-1)*(d<=2))
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(t,label=y.astype(int)),num_boost_round=115)
        self.full=full
        if full:
            self.et=tree().fit(t,y)
            self.lam=lgb.train(dict(PARAMS,objective='lambdarank',lambdarank_truncation_level=int(.11*len(y)/len(tags))),
                lgb.Dataset(t,label=y.astype(int),group=[len(dataset35(i)[1]) for i in tags]),num_boost_round=115)
        return self
    def scores(self,x):
        t=self.scale.transform(x).clip(-4,4)
        u={n:m.decision_function(t[:,:k]) for n,(k,m) in self.lr.items()}
        u['gb']=self.gb.predict(t,num_threads=1,raw_score=True)
        u['blend']=.55*u['history']+.2*u['near']+.25*u['gb']
        if self.full:
            u['et']=self.et.predict_proba(t)[:,1]
            u['lambda']=self.lam.predict(t,num_threads=1,raw_score=True)
        return u

def trial(tags,tests):
    m=Rank35().fit(tags)
    a=defaultdict(list)
    for i in tests:
        x,y,d=dataset35(i)
        for n,s in m.scores(x).items():a[n].append(match(y,s,d==1,.35)['error'])
    for n,v in a.items():print(n,np.round([np.mean(v),*v],4))
if __name__=='__main__':
    with threadpool_limits(1):
        learn33.init()
        trial(TRAIN if '--all' in sys.argv else FOLDS,DEV)
