from dev40 import *
from sklearn.model_selection import GroupKFold
from scipy.special import expit
def prep40():
    learn33.init()
    for t in (*TRAIN,*VALID,4,7):
        r=rows36(t)
        g=indices([t])
        np.savez(R/f'meta40_{t}.npz',index=g,owner=[owner(row) for row in r])
def groups40(tags):
    off=0;allidx=[];owners=[]
    for t in tags:
        with np.load(R/f'meta40_{t}.npz') as p:
            allidx.append(p['index']+off)
            off+=len(p['owner'])
            owners.extend(p['owner'])
    return np.concatenate(allidx),np.asarray(owners)

def train_pair(tags,tests):
    x,y,d=join40(tags);v,a,b=join40(tests)
    scale=StandardScaler().fit(x)
    x=scale.transform(x).clip(-4,4);v=scale.transform(v).clip(-4,4)
    pairs,g=groups40(tags)
    assert np.all(d[pairs]==np.arange(1,5))
    oof=np.zeros(len(x))
    for i,j in GroupKFold(4).split(x,y,g):
        lr=LogisticRegression(C=.001,max_iter=300).fit(x[i],y[i])
        oof[j]=lr.decision_function(x[j])
    hardness=expit((oof[pairs[:,1]]-.35)/.55)
    win=expit((oof[pairs[:,0]]-oof[pairs[:,1]])/.7)
    u={}
    for n,factor in [('standard',np.ones_like(win)),('reject',1-.95*hardness),('challenge',1+3*hardness),('gap',.15+.85*win),('inverted',1.2-win)]:
        w=np.ones(len(x))
        w[pairs[:,0]]=factor
        w/=w.mean()
        lr=LogisticRegression(C=.0015,max_iter=300).fit(x,y,sample_weight=w)
        u[n]=lr.decision_function(v)
        print(n,metric(a,b,u[n]),flush=True)
    w=np.ones(len(x))
    w[pairs[:,1]]=1+3*expit((oof[pairs[:,0]]-.6)/.6)
    for n,weight in [('double',w),('easy',1/w)]:
        m=LogisticRegression(C=.001,max_iter=300).fit(x,y,sample_weight=weight)
        print(n,metric(a,b,m.decision_function(v)),flush=True)
    residual=np.zeros(len(x));residual[pairs[:,0]]=hardness
    mask=y
    gb=lgb.train(dict(PARAMS,objective='regression'),lgb.Dataset(x[mask],label=residual[mask]),num_boost_round=90)
    pred=gb.predict(v,num_threads=1)
    for z in [-3,-1,1,3]:print('risk',z,metric(a,b,u['standard']+z*pred))
if __name__=='__main__':
    if '--cached' not in sys.argv:prep40()
    with threadpool_limits(1):train_pair(TRAIN,VALID)
