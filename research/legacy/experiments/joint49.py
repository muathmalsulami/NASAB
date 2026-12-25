from fit49 import *
from path48 import view48,evidence
class PathHunks(nn.Module):
    def __init__(self,d,r):
        super().__init__()
        self.edit=HunkNet(d,32)
        self.edit.read=nn.Identity()
        self.route=nn.Sequential(nn.Linear(r,64),nn.SiLU(),nn.Dropout(.18),nn.Linear(64,32),nn.SiLU())
        self.gate=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Dropout(.18))
        self.joint=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
    def forward(self,x,r):
        e=self.edit
        mask=x[...,0:1]
        def pool(z):
            return torch.cat([(z*mask).sum(2)/mask.sum(2).clamp(min=1),z.masked_fill(mask==0,-6).amax(2)],2)
        u=e.inp(x[...,2:])
        v=pool(u)
        h=e.inner(torch.cat([u,torch.cat([v,v.flip(1)],2)[:,:,None].expand(-1,-1,x.shape[2],-1)],-1))
        j=torch.cat([v,pool(h)],2)
        z=self.gate(torch.cat([j.mean(1),j.amax(1)],1))
        route=self.route(r)
        logits=self.joint(torch.cat([route,z[:,None].expand(-1,6,-1)],2))
        score=logits.logsumexp(1)
        return score[:,0]-score[:,1],logits,e.reconstruct(h).squeeze(-1)
def train50(x,h,v,k,seed,beta):
    torch.manual_seed(seed)
    m=PathHunks(x.shape[-1]-2,h.shape[-1]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.04)
    out=[]
    for epoch in range(16):
        m.train()
        for j in torch.randperm(len(x)//2,device='cuda').split(224):
            idx=(j[:,None]*2+torch.arange(2,device='cuda')).flatten()
            u=x[idx]
            score,logits,labels=m(u,h[idx])
            s=score.view(-1,2)
            main=F.binary_cross_entropy_with_logits(score,(idx%2==0).float())
            order=F.cross_entropy(logits.flatten(1),idx%2)
            rank=F.softplus(s[:,1]-s[:,0]).mean()
            valid=u[...,0]
            patches=F.binary_cross_entropy_with_logits(labels,u[...,1].clamp(0,1),reduction='none')
            aux=((patches*valid).sum((1,2))/valid.sum((1,2)).clamp(min=1)).mean()
            loss=main+beta*order+.35*aux+.18*rank
            opt.zero_grad();loss.backward();opt.step()
        if epoch==10:opt.param_groups[0]['lr']=.0005
        if epoch in (6,10,15):
            m.eval()
            with torch.inference_mode():out.append(torch.cat([m(v[i:i+512],k[i:i+512])[0] for i in range(0,len(v),512)]).cpu().numpy())
    return out
if __name__=='__main__':
    x,sc=pack49(['clean'])
    x=x[np.load(R/'align49.npy')]
    v,_=pack49(VALID,sc)
    with np.load(R/'windows48.npz') as z:h=evidence(z['raw'],z['trees'])
    k=view48(VALID)
    mu=h.mean((0,1));sd=h.std((0,1)).clip(.001)
    h,k=[torch.as_tensor(((z-mu)/sd).clip(-5,5),device='cuda') for z in (h,k)]
    _,_,y,d,_,_=panel(VALID)
    base=np.load(R/'dev44.npz')['base']
    runs=[]
    for i,w in enumerate((.3,0.,1.,.15)):
        runs.append(train50(x,h,v,k,189+i,w))
        val=np.mean(runs,(0,1))
        print(i,[metric(y,d,base+z*val) for z in (.12,.25,.4,.55)],metric(y,d,val),flush=True)
        np.savez_compressed(R/'joint49.npz',scores=runs)
