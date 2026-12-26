from network41 import torch,nn,F
from dev40 import VALID,metric,R
from trial43 import panel
import numpy as np

def data98(tags,stats=None):
    xs=[];ys=[]
    for t in tags:
        with np.load(R/f'micro98_{t}.npz') as z:
            xs.append(z['x']);ys.append(z['y'])
    x=np.concatenate(xs)
    valid=x[...,0]>0
    if stats is None:
        v=x[valid].astype('f')
        stats=v.mean(0),v.std(0).clip(.04)
    x=torch.as_tensor(x,device='cuda').float()
    mu,sd=[torch.as_tensor(s,device='cuda') for s in stats]
    mask=torch.as_tensor(valid,device='cuda')
    x=((x-mu)/sd).clip(-5,5).masked_fill(~mask[...,None],0)
    return (x,mask,torch.as_tensor(np.concatenate(ys),device='cuda').float()),stats

class Micro98(nn.Module):
    def __init__(self):
        super().__init__()
        def net(n,k):return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,k))
        self.embed=net(80,32)
        self.context=net(32*5+1,32)
        self.residual=net(32,1)
        self.one=net(128*2+1,1)
        self.joint=net(128*2+1,1)
    def forward(self,x,mask,prior):
        def pool(h):
            v=mask.unsqueeze(-1)
            mean=(h*v).sum(2)/v.sum(2).clamp_min(1)
            mx=h.masked_fill(~v,-1e4).amax(2).masked_fill(~v.any(2),0)
            return torch.cat([mean,mx],-1)
        h=self.embed(x)
        f=pool(h)
        p=prior[:,None,None,None].expand(-1,2,x.shape[2],1)
        ctx=torch.cat([f,f.flip(1)],-1)[:,:,None].expand(-1,-1,x.shape[2],-1)
        z=self.context(torch.cat([h,ctx,p],-1))
        arm=torch.cat([f,pool(z)],-1)
        local=self.one(torch.cat([arm,arm.flip(1),p[:,:,0]],-1)).squeeze(-1)
        delta=self.joint(torch.cat([arm.mean(1),arm.amax(1),prior[:,None]],1)).flatten()
        return delta,local,self.residual(z).squeeze(-1)
def fit98():
    tags=[f'train{i}' for i in range(34)]
    (x,mask,labels),stats=data98(tags)
    np.savez(R/'norm98.npz',mu=stats[0],sd=stats[1])
    (v,m,none),_=data98(VALID,stats)
    assert torch.all(none==-1) and torch.equal(labels>=0,mask)
    cache=np.load(R/'counter70.npz')
    assert cache['cap82']
    p,q=[torch.as_tensor(cache[k][:,0],device='cuda').float().clamp(-5,5) for k in ['train','dev']]
    assert len(x)==len(p) and len(v)==len(q)
    y,d=panel(VALID)[2:4]
    active=np.load(R/'cold64.npy')>=-2
    base=np.load(R/'dev91.npz')['score']
    bce=F.binary_cross_entropy_with_logits
    runs=[]
    for seed in range(4):
        torch.manual_seed(980+seed)
        net=Micro98().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        series=[]
        for epoch in range(13):
            if epoch==9:opt.param_groups[0]['lr']=.00045
            net.train()
            for ix in torch.randperm(len(x)//2,device='cuda').split(384):
                j=(2*ix[:,None]+torch.arange(2,device='cuda')).flatten()
                a,b,c=net(x[j],mask[j],p[j])
                l=labels[j].clamp_min(0)
                loss=bce(p[j]+a,(j%2==0).float())
                aux=(bce(c,l,reduction='none')*mask[j]).sum((1,2))/mask[j].sum((1,2)).clamp_min(1)
                loss=loss+.35*aux.mean()+.3*bce(b,l.amax(2))
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (4,8,12):
                net.eval()
                with torch.no_grad():
                    series.append(torch.cat([net(*b)[0] for b in zip(v.split(512),m.split(512),q.split(512))]).cpu().numpy())
                torch.save(net.state_dict(),R/f'micro98_{seed}_{epoch}.pt')
        runs.append(series)
        z=np.mean(runs,(0,1))
        print(seed,[metric(y,d,base+active*w*z) for w in (0,.25,.5,1.)],flush=True)
        np.savez_compressed(R/'dev98.npz',scores=runs)
if __name__=='__main__':fit98()
