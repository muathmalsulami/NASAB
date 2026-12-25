from trial43 import panel,TRAIN,VALID,R,metric
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(3)
torch.set_float32_matmul_precision('high')
def indices46(tags):
    with np.load(R/'id46.npz') as z:return torch.as_tensor(np.concatenate([z[str(t)] for t in tags]),device='cuda')
class Siamese(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.branch=nn.Sequential(nn.Dropout(.15),nn.Linear(d,128),nn.LayerNorm(128),nn.SiLU())
        self.pair=nn.Sequential(nn.Dropout(.25),nn.Linear(384,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x):
        a,b=self.branch(x).unbind(1)
        return self.pair(torch.cat([a+b,(a-b).abs(),a*b],1)).flatten()
def run(vectors,pre,dev,seed,layers):
    torch.manual_seed(seed)
    z=vectors[:,layers,:].flatten(1).float()
    std,mu=torch.std_mean(z[pre.flatten()],0)
    z=((z-mu)/std.clamp(min=1.e-5)).clamp(-5,5)
    net=Siamese(z.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025)
    out=[]
    for epoch in range(10):
        net.train()
        for j in torch.randperm(len(pre)//2,device='cuda').split(384):
            ix=pre.view(-1,2,2)[j].reshape(-1,2)
            s=net(z[ix]).view(-1,2)
            point=(F.softplus(-s[:,0])+F.softplus(s[:,1])).mean()*.5
            loss=point+.3*F.softplus(s[:,1]-s[:,0]).mean()
            opt.zero_grad();loss.backward();opt.step()
        if epoch==6:opt.param_groups[0]['lr']=.0004
        if epoch in (2,5,9):
            net.eval()
            with torch.no_grad():out.append(torch.cat([net(z[k]) for k in dev.split(1024)]).cpu().numpy())
    torch.save(net.state_dict(),R/f'net46_{seed}.pt')
    return np.array(out)
if __name__=='__main__':
    vectors=torch.as_tensor(np.load(R/'vectors46.npy'),device='cuda')
    assert vectors.isfinite().all() and (vectors.abs().sum((1,2))>0).all()
    pre=indices46(['pre']);dev=indices46(VALID)
    _,_,a,b,_,_=panel(VALID)
    with np.load(R/'dev44.npz') as w:s=w['base']+.25*w['scores'].mean(0)
    print('base',metric(a,b,s),flush=True)
    results=[]
    for i,layers in enumerate([[1],[0],[0,1,2]]*2):
        out=run(vectors,pre,dev,166+i,layers)
        results.append(out)
        u=np.mean(results,axis=(0,1))
        print(i,layers,[metric(a,b,s+w*u) for w in (0.15,.35,.65)],metric(a,b,u),flush=True)
        np.savez_compressed(R/'dev46.npz',scores=results)
