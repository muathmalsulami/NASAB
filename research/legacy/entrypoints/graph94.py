from serve91 import *
from itertools import combinations
def read94(tags,norm=None):
    a=np.concatenate([np.load(R/f'bond94_{t}.npz')['x'] for t in tags]).astype('f')
    if norm is None:
        r=a[a.any(-1)]
        norm=r.mean(0),r.std(0).clip(.01)
    x=torch.as_tensor(((a-norm[0])/norm[1]).clip(-5,5),device='cuda')
    raw=support(tags)
    e,valid,_=pack63(raw,norm91('stats82.npz','support','spread'))
    return (x,e,valid),norm
class Graph94(nn.Module):
    def __init__(self):
        super().__init__()
        def mlp(n,m):return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Dropout(.14),nn.Linear(64,m))
        self.edge=mlp(82,24)
        self.node=mlp(224,24)
        self.encode=mlp(24*4+1,32)
        self.role=mlp(32,3)
        self.read=mlp(35*2+24*2+2,1)
        self.register_buffer('ix',torch.tensor(list(combinations(range(4),2))))
    def forward(self,x,e,mask,p):
        i,j=self.ix.T
        ok=mask[:,i]&mask[:,j]
        enabled=torch.cat([torch.ones_like(mask[:,:1]),mask,mask,ok],1)
        edges=self.edge(x.masked_fill(~enabled[:,:,None],0))
        l,r=edges[:,1:5],edges[:,5:9]
        core=edges[:,0]
        u=self.node(e.masked_fill(~mask[:,:,None],0))
        v=self.encode(torch.cat([l+r,abs(l-r),u,core[:,None].expand(-1,4,-1),p[:,None,None].expand(-1,4,-1)],2))
        role=self.role(v)
        h=torch.cat([v,role],2).masked_fill(~mask[:,:,None],0)
        joined=edges[:,9:].masked_fill(~ok[:,:,None],0).sum(1)
        inp=torch.cat([h.sum(1),h.square().sum(1),joined,core,p[:,None],mask.sum(1,keepdim=True)],1)
        return self.read(inp).flatten()*mask.any(1),role
def run94(n):
    tags=[f'train{i}' for i in range(n)]
    (x,e,ok),norm=read94(tags)
    np.savez(R/f'norm94_{n}.npz',mean=norm[0],std=norm[1])
    (v,f,valid),_=read94(VALID,norm)
    paid=valid&torch.as_tensor(np.load(R/'dev91.npz')['paid'],device='cuda')
    labels=torch.as_tensor(support(tags)[:,:,1],device='cuda',dtype=torch.long)
    cache=np.load(R/'counter70.npz')
    p,q=[torch.as_tensor(cache[k][:,0],device='cuda') for k in ('train','dev')]
    y,d=panel(VALID)[2:4]
    base=np.load(R/'dev91.npz')
    runs=[]
    for seed in range(4):
        torch.manual_seed(940+seed)
        m=Graph94().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        out=[]
        for epoch in range(15):
            if epoch==10:opt.param_groups[0]['lr']=.0005
            m.train()
            for j in torch.randperm(len(x),device='cuda').split(768):
                use=draw(ok[j])
                delta,role=m(x[j],e[j],use,p[j])
                aux=F.cross_entropy(role[use],labels[j][use])
                loss=F.binary_cross_entropy_with_logits(p[j]+delta,(j%2==0).float())+.42*aux
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,9,14):
                m.eval()
                with torch.no_grad():
                    out.append(torch.cat([m(*b)[0] for b in zip(*(a.split(512) for a in (v,f,paid,q)))]).cpu().numpy())
                torch.save(m.state_dict(),R/f'graph94_{n}_{seed}_{epoch}.pt')
        runs.append(out)
        np.savez_compressed(R/f'dev94_{n}.npz',scores=runs)
        gain=np.mean(runs,(0,1))
        print(seed,[metric(y,d,base['score']+w*(gain-base['delta'])) for w in (.25,.5,.75)],flush=True)
if __name__=='__main__':run94(34)
