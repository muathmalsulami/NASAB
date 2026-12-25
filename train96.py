from serve91 import *
from temporal76 import chronology76
def panel96(tags,sc=None):
    z,norm=load78(tags,None if sc is None else sc[0])
    data=[]
    for t in tags:
        x=np.load(R/f'archive96_{t}.npz')['x'].astype('f')
        if not str(t).startswith('train'):
            g=np.load(R/f'graphs41_{t}.npz')
            exp=np.load(R/f'exposure{t}.npz')['data']
            price=np.where(exp[:,:,1]>0,2048+exp[:,:,1]+(1-exp[:,:,0])*(8192+exp[:,:,2:6].sum(2)),0).sum(1)
            x[(g['x'][:,330]!=0)|(price!=g['spent'])]=0
        data.append(x)
    a=np.concatenate(data)
    mu,sd=(a.mean((0,1)),a.std((0,1)).clip(.01)) if sc is None else sc[1:]
    return torch.cat([z,torch.as_tensor(((a-mu)/sd).clip(-5,5),device='cuda')],2),(norm,mu,sd)
class Context96(All77):
    def __init__(self):
        super().__init__()
        self.mod=nn.Sequential(nn.Linear(59+24,48),nn.SiLU(),nn.Dropout(.25),nn.Linear(48,24))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)
    def forward(self,z):
        def modify(m,args,h):
            return h+self.mod(torch.cat((h,z[:,:,142:]),2))
        h=self.encoder.register_forward_hook(modify)
        try:return super().forward(z[:,:,:142])
        finally:h.remove()
def fit96(n):
    x,sc=panel96([f'train{i}' for i in range(n)])
    assert n==34
    np.savez(R/'norm96.npz',mean=sc[1],std=sc[2])
    v,_=panel96(VALID,sc)
    t,_=panel96(TRAIN,sc)
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    gaps=chronology76(np.load(R/'cadence69.npy'))
    span=torch.as_tensor(np.digitize(gaps,[2,4,9]),device='cuda',dtype=torch.long)
    y,d=panel(VALID)[2:4]
    base=np.load(R/'dev91.npz')['score']
    ref=np.load(R/'dev79.npz')['scores'][:,-1].mean(0)
    active=np.load(R/'cold64.npy')>=-2
    runs=[]
    for seed in range(4):
        torch.manual_seed(seed+960)
        net=Context96().cuda()
        w=torch.load(R/f'all79_{seed}_8.pt',weights_only=True)
        net.load_state_dict(w,strict=False)
        opt=torch.optim.AdamW([dict(params=[v for k,v in net.named_parameters() if k in w],lr=.0002),dict(params=net.mod.parameters(),lr=.002)])
        pred=[]
        for epoch in range(16):
            if epoch==10:opt=torch.optim.AdamW(net.parameters(),lr=.0004)
            net.train()
            for j in torch.randperm(len(x) if epoch<10 else len(t),device='cuda').split(640):
                if epoch<10:
                    score,a,b,c=net(x[j])
                    loss=F.cross_entropy(c,4*(j%2))+.55*F.cross_entropy(b.flatten(0,1),span[j].flatten())+.2*F.cross_entropy(a.flatten(1),j%2)
                else:
                    score,*_=net(t[j])
                    loss=F.binary_cross_entropy_with_logits(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,9,11,15):
                net.eval()
                with torch.no_grad():pred.append(torch.cat([net(q)[0] for q in v.split(512)]).cpu().numpy())
                torch.save(net.state_dict(),R/f'context96_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev96.npz',scores=runs)
        z=np.mean(runs,0)
        print(seed,[metric(y,d,s) for s in (z[-1],base+.2*active*(z[-1]-ref),base+.45*active*(z[-2:].mean(0)-ref))],flush=True)
if __name__=='__main__':fit96(34)
