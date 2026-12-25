from utility70 import *
def choose70(s,cold,delta,util,cat,info,weight=.5,branch=True,stop=0):
    fees,trees,price,spent,room,cap=info
    active=cold>=-2
    out=np.where(active,s,cold)
    bill=spent*active
    left=cap-bill.sum()
    assert left>=0
    paid=np.zeros_like(price,dtype=bool)
    walk=np.zeros_like(active)
    for i in np.argsort(abs(out-1.8),kind='stable'):
        if not active[i]:continue
        n=2
        if trees[i] and (branch or cat[i,:2,0].sum()<2) and min(left,room[i]-bill[i])>=6*20480:
            assert 0<=fees[i]<=6*20480
            left-=fees[i];bill[i]+=fees[i];walk[i]=True
            n=4
        actions=[j for j in range(n) if cat[i,j,0]]
        last=-1
        for turn in range(2):
            if not actions or min(left,room[i]-bill[i])<4096+2*LIMIT61:break
            j=max(actions,key=lambda k:util[i,last+1,k])
            if util[i,last+1,j]<stop:break
            cost=int(price[i,j])
            assert 2048<=cost<=4096+2*LIMIT61
            left-=cost;bill[i]+=cost
            paid[i,j]=True
            out[i]=s[i]+weight*delta[i,index70(last,j)]
            last=j
            actions.remove(j)
    assert bill.sum()+left==cap and left>=0 and np.all(bill<=room)
    assert not paid[~walk,2:].any() and not paid[~active].any() and paid.sum(1).max()<=2
    return out,bill,paid,walk
def replay70(value,**kwargs):
    cold=np.load(R/'cold64.npy')
    base=prior61()
    delta=np.load(R/'counter70.npz')['dev']
    cat=catalog(VALID)
    idx=0;parts=[]
    for t in VALID:
        info=evidence64(t)
        sub=slice(idx,idx+len(info[0]));idx=sub.stop
        parts.append(choose70(base[sub],cold[sub],delta[sub],value[sub],cat[sub],info,**kwargs))
    assert idx==len(base)
    return tuple(map(np.concatenate,zip(*parts)))
if __name__=='__main__':
    value=np.load(R/'values70.npy')
    y,d=panel(VALID)[2:4]
    f=np.load(R/'dev65.npz')
    base=f['base']+.5*f['out'].mean(0)[0,1]
    s,c,m,b=replay70(value*0,branch=False)
    np.testing.assert_array_equal(m,f['paid'])
    np.testing.assert_array_equal(c,f['bill'])
    np.testing.assert_allclose(s,base,atol=.003)
    for branch in (False,True):
        for stop in (0,.1):
            s,c,m,b=replay70(value,branch=branch,stop=stop)
            print(branch,stop,metric(y,d,s),m.sum(0),c.sum(),flush=True)
            np.savez_compressed(R/f'policy70_{branch}_{stop}.npz',pred=s,cost=c,paid=m,walk=b)
