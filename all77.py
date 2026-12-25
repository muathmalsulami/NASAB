from temporal76 import *
from itertools import permutations
ORD77=list(permutations(range(1,5)))
def encode77(order):
    seq=(0,)+order
    return [EDGES.index(tuple(sorted((seq[i],seq[j])))) for i,j in EDGES]
class All77(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('perms',torch.tensor([encode77(p) for p in ORD77]))
        self.encoder=nn.Sequential(nn.Linear(95,64),nn.SiLU(),nn.Dropout(.14),nn.Linear(64,24),nn.SiLU())
        self.time=nn.Sequential(nn.Linear(72,48),nn.SiLU(),nn.Linear(48,4))
        self.mlp=nn.Sequential(nn.Linear(280,96),nn.SiLU(),nn.Dropout(.18),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,2))
    def forward(self,z):
        u=self.encoder(z)
        mean=u[:,4:].mean(1,keepdim=True).expand_as(u)
        mx=u[:,4:].amax(1,keepdim=True).expand_as(u)
        t=self.time(torch.cat([u,mean,mx],2))
        aligned=torch.cat([u,t],2)[:,self.perms]
        scores=self.mlp(aligned.flatten(2))
        alt=scores.view(len(z),4,6,2).logsumexp(2)
        visible=alt[:,:,0]
        missing=alt[:,:,1].logsumexp(1,keepdim=True)
        logits=torch.cat([visible,missing],1)
        return logits[:,0]-logits[:,1:].logsumexp(1),scores,t,logits
def train77():
    x,sc=pack76([f'train{i}' for i in range(34)])
    v,_=pack76(VALID,sc)
    t,_=pack76(TRAIN,sc)
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    gaps=chronology76(np.load(R/'cadence69.npy'))
    span=torch.as_tensor(np.digitize(gaps,[2,4,9]),device='cuda',dtype=torch.long)
    y,d=panel(VALID)[2:4]
    base=prior77()
    active=np.load(R/'cold64.npy')>=-2
    runs=[]
    for seed in range(4):
        torch.manual_seed(seed+770)
        net=All77().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        pred=[]
        for epoch in range(20):
            if epoch==14:opt=torch.optim.AdamW(net.parameters(),lr=.0004)
            net.train()
            for j in torch.randperm(len(x) if epoch<14 else len(t),device='cuda').split(512):
                if epoch<14:
                    score,a,b,c=net(x[j])
                    loss=F.cross_entropy(c,4*(j%2))+.45*F.cross_entropy(b.flatten(0,1),span[j].flatten())
                    loss=loss+.2*F.cross_entropy(a.flatten(1),j%2)
                else:
                    score,*_=net(t[j])
                    loss=F.binary_cross_entropy_with_logits(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (8,13,15,19):
                net.eval()
                with torch.no_grad():
                    pred.append(torch.cat([net(q)[0] for q in v.split(512)]).cpu().numpy())
                torch.save(net.state_dict(),R/f'all77_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev77.npz',scores=runs)
        z=np.mean(runs,0)
        print(seed,[metric(y,d,s) for s in (z[-1],base+.2*active*z[1],base+.2*active*z[-1])],flush=True)
def prior77():
    active=np.load(R/'cold64.npy')>=-2
    ref=np.load(R/'dev59.npz')['scores'][0].mean((0,1))
    return np.load(R/'policy70_False_0.npz')['pred']+.7*active*(np.load(R/'dev76.npz')['scores'][:,1:].mean((0,1))-ref)
if __name__=='__main__':train77()
