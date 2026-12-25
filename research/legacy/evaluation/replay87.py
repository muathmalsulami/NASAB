from expanded83 import *
from policy70 import evidence64,index70,prior61,catalog
def size87(tags):
    x,p=map(np.concatenate,zip(*[(f['x'],f['price']) for t in tags for f in [np.load(R/f'sizes87_{t}.npz')]]))
    return x,p
def purchase87(initial,util,meta,info,sizes,listing,allow_nested,active):
    fees,trees,price,spent,room,cap=info
    n=len(initial)
    bill=spent*active
    left=cap-bill.sum()
    assert left>=0
    paid=np.zeros_like(price,dtype=bool)
    walk=np.zeros(n,bool)
    seen=np.zeros_like(listing,dtype=bool)
    for i in np.argsort(abs(initial-2.1),kind='stable'):
        if not active[i]:continue
        def available():return min(left,room[i]-bill[i])
        if available()>=listing[i,0]:
            left-=listing[i,0];bill[i]+=listing[i,0];seen[i,0]=True
        stop=2
        if trees[i] and (allow_nested or meta[i,:2,0].sum()<2) and available()>=6*20480:
            assert 0<=fees[i]<=6*20480
            left-=fees[i];bill[i]+=fees[i];walk[i]=True
            if available()>=listing[i,1]:
                left-=listing[i,1];bill[i]+=listing[i,1];seen[i,1]=True
            stop=4
        actions=[]
        for j in range(stop):
            if not meta[i,j,0]:continue
            if seen[i,j//2] and sizes[i,j//2,j%2,1:3].max()>LIMIT61:continue
            actions.append(j)
        prev=-1
        for turn in range(2):
            if not actions or available()<4096+2*LIMIT61:break
            j=max(actions,key=lambda k:util[i,prev+1,k])
            amount=int(price[i,j])
            assert 2048<=amount<=4096+2*LIMIT61
            bill[i]+=amount;left-=amount;paid[i,j]=True
            actions.remove(j)
            prev=j
    assert not seen[~walk,1].any() and not paid[~walk,2:].any()
    assert not seen[~active].any() and not paid[~active].any()
    assert np.all(bill<=room) and left>=0 and left+bill.sum()==cap
    return paid,walk,seen,bill
def replay87(branch):
    f=np.load(R/'counter70.npz')
    assert f['cap82']
    cold=np.load(R/'cold64.npy')
    mask=cold>=-2
    initial=score83()-np.load(R/'policy70_False_0.npz')['pred']+np.load(R/'dev65.npz')['base']
    u=np.load(R/'values70.npy')
    x,p=size87(VALID)
    meta=catalog(VALID)
    parts=[];offset=0
    for t in VALID:
        info=evidence64(t)
        n=len(info[0]);j=slice(offset,offset+n)
        parts.append(purchase87(initial[j],u[j],meta[j],info,x[j],p[j],branch,mask[j]))
        offset+=n
    paid,walk,seen,bill=map(np.concatenate,zip(*parts))
    delta=np.zeros(len(initial))
    table=f['dev']
    for i,act in enumerate(paid):
        keys=np.flatnonzero(act)
        if len(keys):delta[i]=table[i,index70(keys[0] if len(keys)>1 else -1,keys[-1])]
    np.savez_compressed(R/f'replay87_{branch}.npz',paid=paid,walk=walk,seen=seen,bill=bill,base=initial,delta=delta)
    return initial+.75*delta,paid,walk,seen,bill
if __name__=='__main__':
    y,d=panel(VALID)[2:4]
    for b in (False,True):
        s,m,w,a,c=replay87(b)
        print(b,metric(y,d,s),m.sum(),w.sum(),a.sum(0),c.sum())
