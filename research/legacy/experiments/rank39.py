from hunks39 import *
from sklearn.model_selection import GroupKFold
def load39(tags):
    a=[];b=[];c=[]
    for t in tags:
        with np.load(R/f'hunks39_{t}.npz') as z:
            assert z['digest'].tolist()==[sha(str(r['digests']).encode()) for r in rows36(t)]
            if t not in TRAIN:assert (z['target']==-1).all()
            a.append(z['x']);b.append(z['target']);c.append(z['size'])
    return np.concatenate(a),np.concatenate(b),np.concatenate(c)

def local_model(x,y,w):
    return lgb.train(dict(PARAMS,objective='cross_entropy',num_leaves=13,min_data_in_leaf=55),lgb.Dataset(x,label=y,weight=w),num_boost_round=95)
def pooling(model,x,sizes):
    p=model.predict(x,num_threads=1).clip(.0001,.9999)
    start=np.r_[0,np.cumsum(sizes)[:-1]]
    def total(a):return np.add.reduceat(a,start)
    weight=np.exp(x[:,0])
    mean=total(p)/sizes
    maxp=np.maximum.reduceat(p,start)
    minp=np.minimum.reduceat(p,start)
    out=np.c_[mean,maxp,minp,maxp-minp,np.sqrt(np.maximum(0,total((p-np.repeat(mean,sizes))**2)/sizes)),
              total(weight*p)/total(weight),total(np.log1p(-p)),np.log1p(total(p>.5)),np.log1p(total(p>.75)),
              np.log1p(total(p*weight)),np.log1p(sizes)]
    return out

class Latent:
    def fit(self):
        x,y,d=merge37(TRAIN)
        h,t,n=load39(TRAIN)
        owner_ids=np.array([owner(r) for j in TRAIN for r in rows36(j)])
        ix=np.repeat(np.arange(len(n)),n)
        keep=(t>=0)&(d[ix]<=2)
        w=1/np.sqrt(n[ix])
        oof=np.zeros((len(n),11))
        for train,val in GroupKFold(4).split(x,y,owner_ids):
            assert not set(owner_ids[train])&set(owner_ids[val])
            mask=np.isin(ix,train)
            z=mask&keep
            model=local_model(h[z],t[z],w[z])
            oof[val]=pooling(model,h[~mask],n[val])
        self.local=local_model(h[keep],t[keep],w[keep])
        self.scale=StandardScaler().fit(np.c_[x,oof])
        v=self.scale.transform(np.c_[x,oof]).clip(-4,4)
        self.lr=LogisticRegression(C=.002,max_iter=500).fit(v,y)
        self.gb=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(v,label=y.astype(int)),num_boost_round=115)
        self.local_scale=StandardScaler().fit(oof)
        self.head=LogisticRegression(C=.01,max_iter=300).fit(self.local_scale.transform(oof).clip(-4,4),y)
        return self
    def extra(self,tags):
        h,_,sizes=load39(tags)
        return pooling(self.local,h,sizes)
    def scores(self,x,z,prior):
        v=self.scale.transform(np.c_[x,z]).clip(-4,4)
        lr=self.lr.decision_function(v)
        gb=self.gb.predict(v,raw_score=True,num_threads=1)
        local=self.head.decision_function(self.local_scale.transform(z).clip(-4,4))
        return dict(latent_lr=lr,latent_gb=gb,local=local,corrected=.8*prior+.2*local,
                    latent=.45*prior+.35*lr+.2*gb,stack=.65*lr+.35*gb)

def dev():
    learn33.init()
    m=Latent().fit()
    old=ClockRank().fit(TRAIN)
    x,y,d=merge37(DEVELOP)
    s=old.scores(x)
    scores={'baseline':s['ensemble'],**m.scores(x,m.extra(DEVELOP),s['ensemble'])}
    for k,v in scores.items():
        ix=np.argsort(-v)
        used=ix[:1+np.argmax(np.cumsum(y[ix])>=.35*sum(d==1))]
        print(k,np.round([match(y[i],v[i],d[i]==1,.35)['error'] for i in [slice(None),*np.split(np.arange(len(v)),np.cumsum([len(rows36(t)) for t in DEVELOP])[:-1])]],4),sum(d[used]==2))
if __name__=='__main__':
    with threadpool_limits(1):dev()
