from fit98 import *
from motif115 import build
class Motif(nn.Module):
    def __init__(self):
        super().__init__()
        self.arm=nn.Sequential(nn.Linear(36,32),nn.SiLU(),nn.Dropout(.2),nn.Linear(32,16))
        self.local=nn.Sequential(nn.Linear(33,24),nn.SiLU(),nn.Linear(24,1))
        self.head=nn.Sequential(nn.Linear(35,32),nn.SiLU(),nn.Dropout(.25),nn.Linear(32,1))
    def forward(self,x,p):
        h=self.arm(x)
        z=torch.cat([h,h.flip(1),p[:,None,None].expand(-1,2,1)],2)
        f=self.local(z)
        v=torch.cat([h,f],2)
        delta=self.head(torch.cat([v.mean(1),v.amax(1),p[:,None]],1))
        return delta.flatten(),f.squeeze(-1)
def fit():
    data=[f'train{j}' for j in range(34)]
    def read(tags):
        return np.concatenate([np.load(R/f'motif115_{t}.npy') for t in tags])
    z=read(data);mu=z.mean((0,1));sd=z.std((0,1)).clip(.03)
    np.savez(R/'norm115.npz',mu=mu,sd=sd)
    def norm(z):return torch.tensor(((z-mu)/sd).clip(-5,5),device='cuda')
    x=norm(z);u=norm(read(VALID))
    f=np.load(R/'counter70.npz')
    p,q=[torch.tensor(f[k][:,0],device='cuda').float().clamp(-5,5) for k in ['train','dev']]
    labels=np.concatenate([np.load(R/f'stream100_{t}.npz')['y'].max(2).clip(0) for t in data])
    assert not labels[::2].any()
    l=torch.tensor(labels,device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    s=np.load(R/'dev91.npz')['score']
    gate=np.load(R/'cold64.npy')>=-2
    runs=[]
    bce=F.binary_cross_entropy_with_logits
    for seed in range(4):
        torch.manual_seed(1150+seed)
        m=Motif().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        out=[]
        for epoch in range(12):
            m.train()
            for ix in torch.randperm(len(x),device='cuda').split(768):
                a,b=m(x[ix],p[ix])
                loss=bce(p[ix]+a,(ix%2==0).float())+.25*bce(b,l[ix])+.05*a.square().mean()
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (3,7,11):
                m.eval()
                with torch.no_grad():out.append(m(u,q)[0].cpu().numpy())
                torch.save(m.state_dict(),R/f'motif115_{seed}_{epoch}.pt')
        runs.append(out)
        delta=np.mean(runs,(0,1))
        print(seed,delta.std(),[metric(y,d,s+w*gate*delta) for w in (.25,.5,1.)],flush=True)
        np.savez_compressed(R/'dev115.npz',scores=runs)
if __name__=='__main__':build();fit()
