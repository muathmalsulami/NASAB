from witness88 import *
from trial45 import correction
def features89(tags):
    return np.concatenate([np.load(R/f'habits89_{t}.npz')['x'] for t in tags]).reshape(-1,50,6,2)
def score89():
    z=np.load(R/'replay87_False.npz')
    return z['base']+.75*z['delta']+.15*np.load(R/'dev88.npz')['scores'].mean((0,1))
def traditional():
    p=np.concatenate([np.load(R/f'prior45_{t}.npz')['p'] for t in TRAIN])
    y=panel(TRAIN)[2]
    a,b=panel(VALID)[2:4]
    base=score89()
    x=features89(TRAIN)
    v=features89(VALID)
    runs=[]
    for cut in (1,6):
        for c in (.0001,.0005,.002):
            u=correction(x[:,:,:cut].reshape(len(x),-1),p,y,v[:,:,:cut].reshape(len(v),-1),c)
            print(cut,c,[metric(a,b,base+w*u) for w in (.5,1.)],flush=True)
            runs.append(u)
    np.savez_compressed(R/'lr89.npz',scores=runs)
class Habits89(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(100,48),nn.SiLU(),nn.Dropout(.3),nn.Linear(48,24),nn.SiLU())
        self.edits=nn.Sequential(nn.Linear(500,48),nn.SiLU(),nn.Dropout(.35),nn.Linear(48,16),nn.SiLU())
        self.clock=nn.Linear(24,3)
        self.delta=nn.Sequential(nn.Linear(42,24),nn.SiLU(),nn.Dropout(.15),nn.Linear(24,1))
    def forward(self,x,p):
        u=self.context(x[:,:,:1].flatten(1))
        v=self.edits(x[:,:,1:].flatten(1))
        shift=self.delta(torch.cat([u,v,p[:,None].clamp(-4,4),p[:,None].abs().clamp(max=4)],1)).flatten()
        return shift,self.clock(u)
def run89():
    train=features89([f'train{j}' for j in range(34)])
    dev=features89(VALID)
    mu,sd=train.mean(0),train.std(0).clip(.01)
    np.savez(R/'norm89.npz',mu=mu,sd=sd)
    x,v=[torch.as_tensor(((z-mu)/sd).clip(-4,4),device='cuda') for z in (train,dev)]
    gap=np.load(R/'cadence69.npy')[:,1:]
    g=np.stack([np.mean(gap==1,1),np.mean(gap<=3,1),np.mean(gap>=10,1)],1)
    g=torch.tensor(g.repeat(2,0),device='cuda',dtype=torch.float32)
    p,q=[torch.tensor(np.load(R/'counter70.npz')[k][:,0],device='cuda') for k in ('train','dev')]
    base=score89()
    active=np.load(R/'cold64.npy')>=-2
    y,d=panel(VALID)[2:4]
    runs=[]
    for seed in range(4):
        torch.manual_seed(seed+890)
        model=Habits89().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        out=[]
        for epoch in range(9):
            model.train()
            for j in torch.randperm(len(x),device='cuda').split(768):
                delta,prior=model(x[j],p[j])
                loss=F.binary_cross_entropy_with_logits(p[j]+delta,(j%2==0).float())+F.binary_cross_entropy_with_logits(prior,g[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (2,5,8):
                model.eval()
                with torch.no_grad():
                    out.append(model(v,q)[0].cpu().numpy())
                torch.save(model.state_dict(),R/f'habits89_{seed}_{epoch}.pt')
        runs.append(out)
        z=np.mean(runs,(0,1))*active
        print(seed,[metric(y,d,base+w*z) for w in (.25,.5,1.)],flush=True)
        np.savez_compressed(R/'dev89.npz',scores=runs)
if __name__=='__main__':run89()
