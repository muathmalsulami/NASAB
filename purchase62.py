from learn61 import *
from heapq import heappush,heappop
def fit62():
    x=np.concatenate([np.load(R/f'support61_train{j}.npz')['x'] for j in range(34)])
    for n in (1,2):
        tmp=x.copy()
        if n==1:tmp[:,1]=0
        ok=tmp[:,:,2].sum(1)==n
        print(n,ok.sum(),(tmp[ok,:,1]<=0).all(1).mean(),flush=True)
    val=np.concatenate([np.load(R/f'support61_{t}.npz')['x'] for t in VALID])
    assert np.all(val[:,:,1]==-1)
    # Offline conditional outputs for possible paid prefixes. Only reveal after payment.
    first=val.copy();first[:,1]=0
    both=np.concatenate((first,val))
    z=np.mean([train61(x,both,s) for s in (40,41,42)],0)
    z=np.stack(np.split(z,2,axis=1),axis=1)
    for i in range(2):
        mask=val[:,:i+1,2].sum(1)
        for count in (1,2):
            tmp=x[:,:i+1]
            ok=tmp[:,:,2].sum(1)==count
            if not ok.any():continue
            clean=(tmp[ok,:,1]<=0).all(1).mean()
            prob=(np.flatnonzero(ok)%2==0).mean()
            z[0,i,mask==count]-=np.log(prob/(1-prob))
            z[1:,i,mask==count]-=np.log(clean)
        z[:,i,mask==0]=0
    np.save(R/'conditional62.npy',z)
def schedule(s,read,available,room,left,weight=.5,penalty=.4,center=1.8):
    heap=[]
    out=s.copy()
    fees=np.zeros_like(room)
    count=np.zeros(len(s),int)
    for i,v in enumerate(s):
        if available[i,0]:heappush(heap,(abs(v-center),i,0))
    reserve=4096+2*LIMIT61
    while heap and left>=reserve:
        key,i,j=heappop(heap)
        if room[i]-fees[i]<reserve:continue
        cost,delta=read(i,j)
        assert 2048<=cost<=reserve
        left-=cost;fees[i]+=cost
        count[i]+=1
        out[i]=s[i]+weight*delta
        if not j and available[i,1]:heappush(heap,(abs(out[i]-center)+penalty,i,1))
    return out,fees,count
def play62(z,**kw):
    preds=[];fees=[];sizes=[];off=0
    s=prior61()
    for t in VALID:
        x=np.load(R/f'support61_{t}.npz')['x']
        f=np.load(R/f'prior45_{t}.npz')
        left=int(f['left'])
        room=f['room']
        def read(i,j):return int(x[i,j,0]),z[j,off+i]
        out,c,count=schedule(s[off:off+len(x)],read,x[:,:,0]>0,room,left,**kw)
        assert (c<=room).all() and c.sum()<=left
        assert np.array_equal(c,(x[:,:,0]*(np.arange(2)<count[:,None])).sum(1))
        off+=len(x)
        preds.append(out);fees.append(c);sizes.append(count)
    return tuple(map(np.concatenate,(preds,fees,sizes)))
if __name__=='__main__':
    if not (R/'conditional62.npy').exists():fit62()
    z=np.load(R/'conditional62.npy')
    _,_,y,d,_,_=panel(VALID)
    for penalty in (0.,.4,1.2):
        for j in (0,1,2):
            s,c,n=play62(z[j],penalty=penalty)
            print(penalty,j,metric(y,d,s),np.bincount(n),flush=True)
