from purchase62 import *
from functools import lru_cache
@lru_cache(None)
def evidence64(t):
    with np.load(R/f'graphs41_{t}.npz') as g,np.load(R/f'prior45_{t}.npz') as f,np.load(R/f'nested64_{t}.npz') as a:
        fees=a['fees'];trees=g['trees'][:,1]
        x=np.concatenate([np.load(R/f'support61_{t}.npz')['x'],a['x']],1)
        assert np.all(x[:,:,1]==-1)
        assert np.all((fees==0)|(trees>0))
        assert np.all((x[:,2:,0].sum(1)==0)|(fees>0))
        spent=g['spent'];room=f['room']+spent;cap=int(f['left'])+spent.sum()
    z=np.load(R/f'exposure{t}.npz')['data']
    price=np.where(z[:,:,1]>0,2048+z[:,:,1]+(1-z[:,:,0])*(8192+z[:,:,2:6].sum(2)),0).sum(1)
    assert np.array_equal(price,spent) and z[:,:,1:6].max()<=8192
    return fees,trees,x[:,:,0],spent,room,cap
def simulate64(scores,cold,z,weight=1.,gate=-2.,strategy='expand'):
    offset=0;out=[];costs=[];masks=[]
    for t in VALID:
        fees,trees,price,spent,room,cap=evidence64(t)
        n=len(fees);sub=slice(offset,offset+n);offset+=n
        active=cold[sub]>=gate
        s=np.where(active,scores[sub],cold[sub])
        gain=z[sub]
        bill=spent*active
        left=cap-bill.sum()
        assert left>=0
        take=np.zeros_like(price,dtype=bool)
        order=np.argsort(abs(s-1.8),kind='stable')
        for i in order:
            if not active[i]:continue
            direct=[j for j in (0,1) if price[i,j]>0]
            others=[]
            if trees[i] and (len(direct)<2 or strategy=='diverse') and strategy!='flat' and min(left,room[i]-bill[i])>=6*20480:
                assert 0<=fees[i]<=6*20480
                left-=fees[i];bill[i]+=fees[i]
                others=[j for j in (2,3) if price[i,j]>0]
            actions=direct+others
            if strategy=='diverse' and direct and others:actions=[direct[0],others[0]]
            for j in actions[:2]:
                if min(left,room[i]-bill[i])<4096+2*LIMIT61:break
                cost=int(price[i,j]);assert 2048<=cost<=4096+2*LIMIT61
                left-=cost;bill[i]+=cost
                take[i,j]=True
                s[i]+=weight*gain[i,j]
        assert left>=0 and bill.sum()+left==cap and np.all(bill<=room)
        assert take.sum(1).max()<=2 and not take[~active].any()
        out.append(s);costs.append(bill);masks.append(take)
    return tuple(map(np.concatenate,(out,costs,masks)))
def evaluate64(z):
    _,_,y,d,_,_=panel(VALID)
    cold=np.load(R/'cold64.npy')
    scores=prior61()
    for mode in ('flat','expand','diverse'):
        results=[]
        for w in (.5,1.,1.5):
            s,c,m=simulate64(scores,cold,z,w,strategy=mode)
            results.append(metric(y,d,s))
        print(mode,results,c.sum(),m.sum(0),flush=True)
