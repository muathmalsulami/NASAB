from branches40 import *
VALID=(*DEVELOP,'39','39b')

def supplement(rows,prices,details,x,cost,rate):
    cap=int(rate*UNIT*sum(len(t['context']) for t in rows))
    left=cap-int(cost.sum())
    charge=cost.copy()
    out=np.zeros_like(details)
    for i in np.argsort(-x[:,0],kind='stable'):
        if x[i,330]!=0:continue
        limit=MAX-(rows[i]['base']+rows[i]['listing'])
        for fee in prices[i]:
            if not fee:break
            if min(left,limit-charge[i])<MAX_PAIR:break
            assert 4096<=abs(fee)<=MAX_PAIR
            charge[i]+=abs(fee);left-=abs(fee)
            if fee<0:break
        else:
            out[i]=details[i]
            continue
        if not fee:out[i]=details[i]
    assert 0<=charge.sum()<=cap and all(r['base']+r['listing']+v<=MAX for r,v in zip(rows,charge))
    return out,charge

def acquire40(tag,rate=.12,fraction=.82):
    rows=rows36(tag)
    x,y,d=fold37(tag,rate*fraction)
    _,cost=acquire(rows,tag,rate*fraction,x[:,0])
    with np.load(R/f'branch40_{tag}.npz') as z:
        assert z['digest'].tolist()==[sha(str(t['digests']).encode()) for t in rows]
        details,prices=z['x'],z['cost']
    out,charge=supplement(rows,prices,details,x,cost,rate)
    np.savez_compressed(R/f'vec40_{tag}_{rate}_{fraction}.npz',x=np.c_[x,out],y=y,d=d,c=charge,base=cost)

def cached(t,rate=.12,fraction=.82):
    with np.load(R/f'vec40_{t}_{rate}_{fraction}.npz') as z:return z['x'],z['y'],z['d']
def join40(tags,**kw):
    return tuple(map(np.concatenate,zip(*(cached(t,**kw) for t in tags))))
def metric(y,d,s):
    idx=np.argsort(-s,kind='stable')
    sel=idx[:1+np.argmax(np.cumsum(y[idx])>=.35*sum(d==1))]
    return round(float(match(y,s,d==1,.35)['error']),5),sum(d[sel]==2),len(sel)
def trial40(tags=TRAIN,tests=VALID):
    x,y,d=join40(tags)
    v,a,b=join40(tests)
    print(x.shape,v.shape,'covered',np.mean(v[:,-38]))
    sc=StandardScaler().fit(x)
    x=sc.transform(x).clip(-4,4);v=sc.transform(v).clip(-4,4)
    for name,k in [('original',-38),('expanded',None)]:
        u=x[:,:k];t=v[:,:k]
        lr=LogisticRegression(C=.002,max_iter=400).fit(u,y).decision_function(t)
        tree=lgb.train(dict(PARAMS,objective='binary'),lgb.Dataset(u,label=y.astype(int)),num_boost_round=115)
        gb=tree.predict(t,raw_score=True,num_threads=1)
        for n,s in [('lr',lr),('gb',gb),('avg',.65*lr+.35*gb)]:
            print(name,n,metric(a,b,s),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):
        if '--trial' not in sys.argv:
            import time
            learn33.init()
            for tag in (*TRAIN,*VALID,4,7):
                for _ in range(150):
                    if (R/f'branch40_{tag}.npz').exists():break
                    time.sleep(2)
                acquire40(tag)
                print(tag,flush=True)
        trial40()
