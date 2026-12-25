from support61 import LIMIT61
from transfer59 import *
from trial43 import panel
def replay61(t,s):
    z=np.load(R/f'exposure{t}.npz')['data']
    g=np.load(R/f'graphs41_{t}.npz')
    f=np.load(R/f'prior45_{t}.npz')
    rows=np.load(R/f'support61_{t}.npz')['x']
    assert (rows[:,:,1]==-1).all()
    price=np.where(z[:,:,1]>0,2048+z[:,:,1]+(1-z[:,:,0])*(8192+z[:,:,2:6].sum(2)),0).sum(1)
    assert np.array_equal(price,g['spent']) and z[:,:,1:6].max()<=8192
    room=f['room'];initial=room.copy();left=int(f['left'])
    out=np.zeros_like(rows);out[:,:,1]=-1
    order=np.argsort(abs(s-1.8),kind='stable')
    for j in range(2):
        for i in order:
            if min(room[i],left)<4096+2*LIMIT61:continue
            if j and out[i,0,0]==0:continue
            cost=int(rows[i,j,0])
            if not cost:continue
            assert 2048<=cost<=4096+2*LIMIT61
            left-=cost;room[i]-=cost
            out[i,j]=rows[i,j]
    assert min(room)>=0 and left>=0 and left+int(out[:,:,0].sum(dtype=float))==int(f['left'])
    return out,initial-room
def valid61(s):
    chunks=np.split(s,np.cumsum([len(np.load(R/f'graphs41_{t}.npz')['y']) for t in VALID])[:-1])
    return tuple(map(np.concatenate,zip(*(replay61(t,m) for t,m in zip(VALID,chunks)))))
def prior61():
    return np.load(R/'profile50_4.npz')['scores'][-1]+.7*np.load(R/'dev59.npz')['scores'][0].mean((0,1))
class Conditional(nn.Module):
    def __init__(self,d):
        super().__init__()
        def net(n,m):return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Dropout(.18),nn.Linear(64,m))
        self.embed=net(d,40)
        self.cause=net(40,3)
        self.logit=net(80,1)
    def forward(self,t,valid):
        z=self.embed(t)
        mask=valid.unsqueeze(-1)
        logits=self.cause(z)
        rep=torch.cat([(z*mask).sum(1)/mask.sum(1).clamp(min=1),z.masked_fill(~mask,-5).amax(1)],1)
        return self.logit(rep).flatten(),logits
def train61(x,u,seed):
    torch.manual_seed(seed)
    mask=x[:,:,2]==1
    scale=StandardScaler().fit(x[:,:,3:][mask])
    def pack(v):
        h=v[:,:,3:]
        z=scale.transform(h.reshape(-1,h.shape[-1])).reshape(h.shape).clip(-5,5)
        return torch.as_tensor(z,device='cuda'),torch.tensor(v[:,:,2]>0,device='cuda')
    a,b=pack(x);v,k=pack(u)
    label=torch.tensor(x[:,:,1],dtype=torch.long,device='cuda')
    m=Conditional(a.shape[-1]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    outputs=[]
    for epoch in range(14):
        m.train()
        for ix in torch.randperm(len(x),device='cuda').split(512):
            valid=b[ix]
            valid[:,1]&=torch.rand(len(ix),device='cuda')>.4
            s,logits=m(a[ix],valid)
            loss=F.cross_entropy(logits[valid],label[ix][valid])
            mask=valid.any(1)
            loss=loss+.6*F.binary_cross_entropy_with_logits(s[mask],(ix%2==0).float()[mask])
            opt.zero_grad();loss.backward();opt.step()
        if epoch in (5,9,13):
            m.eval()
            with torch.inference_mode():
                s,h=m(v,k)
                odds=h.log_softmax(2)[:,:,0]
                out=torch.stack([s,(odds*k).sum(1),odds.masked_fill(~k,0).amin(1)])
                outputs.append(out.cpu().numpy())
    return np.mean(outputs,0)
def run61():
    x=np.concatenate([np.load(R/f'support61_train{j}.npz')['x'] for j in range(34)])
    base=prior61()
    v,c=valid61(base)
    _,_,a,b,_,_=panel(VALID)
    assert len(x)==100404
    print('coverage',np.mean(c>0),np.mean(v[abs(base-1.8)<.3,:,2].max(1)>0),flush=True)
    z=np.mean([train61(x,v,seed) for seed in (40,41,42)],0)
    n=v[:,:,2].sum(1)
    # Remove the effect of how many observations could be bought using training means.
    raw=z.copy()
    for i in range(3):
        z[i,n==0]=0
    for count in (1,2):
        use=x[:,:,2].sum(1)==count
        clean=(x[use,:,1]<=0).all(1).mean()
        pr=(np.flatnonzero(use)%2==0).mean()
        z[0,n==count]-=np.log(pr/(1-pr))
        z[1:,n==count]-=np.log(clean)
    for j,r in enumerate(z):
        print(j,[metric(a,b,base+w*r) for w in (.25,.5,1.)],flush=True)
    np.savez_compressed(R/'dev61.npz',features=z,raw=raw,cost=c)
if __name__=='__main__':run61()
