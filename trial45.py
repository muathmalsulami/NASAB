from witness45 import *
from trial43 import panel
from scipy.optimize import minimize
def replay(t):
    z=np.load(R/f'witness45_{t}.npz')
    f=np.load(R/f'branch40_{t}.npz')
    p=np.load(R/f'prior45_{t}.npz')
    g=np.load(R/f'graphs41_{t}.npz')
    assert np.array_equal(z['digest'],f['digest']) and np.array_equal(z['digest'],g['verify'])
    left=int(p['left']);room=p['room'];prev=room.copy()
    fees=f['cost'];details=f['x'];cost=z['prices'];data=z['z']
    new=np.zeros((len(room),173))
    assert np.all(room>=0) and left>=0
    g_missing=g['x'][:,330]!=0
    for i in np.argsort(abs(p['p']-1.05),kind='stable'):
        if g_missing[i]:continue
        for price in fees[i]:
            if price==0:break
            if min(room[i],left)<MAX_PAIR:break
            left-=abs(price);room[i]-=abs(price)
            if price<0:break
        else:price=0
        if price:continue
        new[i,:38]=details[i]
        if not details[i,0]:continue
        for j,price in enumerate(cost[i]):
            if not price or min(room[i],left)<2*(CAP45+2048):break
            assert 2048<=price<=2*(CAP45+2048)
            left-=price;room[i]-=price
            new[i,38:]=data[i,j]
    assert left>=0 and np.all(room>=0) and left+(prev-room).sum()==int(p['left'])
    return new,p['p'],g['y'],g['d']
def join45(tags):
    return tuple(map(np.concatenate,zip(*(replay(t) for t in tags))))
def correction(x,p,y,v,C):
    scale=StandardScaler().fit(x)
    u=scale.transform(x).clip(-4,4)
    t=scale.transform(v).clip(-4,4)
    def obj(w):
        s=p+u@w
        return np.logaddexp(0,np.where(y,-s,s)).sum()+w@w/(2*C),u.T@(expit(s)-y)+w/C
    return t@minimize(obj,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True).x
def dev45():
    x,p,y,d=join45(TRAIN)
    v,q,a,b=join45(VALID)
    with np.load(R/'dev44.npz') as z:
        s=z['base'];h=z['scores'].mean(0)
    assert len(s)==len(v)
    print('coverage',np.mean(x[:,40]>0),np.mean(v[:,40]>0),np.mean(v[abs(q-1)<.4,40]>0),flush=True)
    for j in (38,173):
        for c in (.0003,.002,.01):
            delta=correction(x[:,:j],p,y,v[:,:j],c)
            print(j,c,[metric(a,b,u+delta) for u in (q,s,s+.28*h)],flush=True)
if __name__=='__main__':
    with threadpool_limits(1):dev45()
