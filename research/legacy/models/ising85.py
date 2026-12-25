from expanded83 import *
class Partition85(nn.Module):
    def __init__(self,per=5):
        super().__init__()
        k=2*per
        i,j=torch.triu_indices(k,k,offset=1)
        states=((torch.arange(1,2**k)[:,None]>>torch.arange(k))%2).float()
        self.register_buffer('endpoints',torch.stack([i,j]))
        self.register_buffer('same',((i//per)==(j//per)).float())
        self.register_buffer('states',states)
        self.register_buffer('both',states[:,i]*states[:,j])
        self.per=per
        self.node=nn.Sequential(nn.Linear(197,48),nn.SiLU(),nn.Dropout(.13),nn.Linear(48,24))
        self.edge=nn.Sequential(nn.Linear(49,24),nn.SiLU(),nn.Linear(24,1))
        self.unary=nn.Sequential(nn.Linear(72,32),nn.SiLU(),nn.Linear(32,1))
        self.null=nn.Sequential(nn.Linear(50,24),nn.SiLU(),nn.Linear(24,1))

    def partition(self,bias,bond,valid):
        i,j=self.endpoints
        # A cut edge costs its learned weight. The null state is handled separately.
        bond=bond*valid[:,i]*valid[:,j]
        sums=torch.zeros_like(bias)
        sums.index_add_(1,i,bond)
        sums.index_add_(1,j,bond)
        n=valid.sum(1).clamp(min=1)
        logits=(bias-sums)@self.states.T+2*bond@self.both.T
        logits=logits.masked_fill((1-valid)@self.states.T>0,-1.e5)
        return logits,torch.logsumexp(logits,1)-torch.log(torch.exp2(n)-1)
    def forward(self,x,prior):
        t=x[:,:,:self.per].reshape(len(x),2*self.per,-1)
        mask=t[...,0]
        f=self.node(t[...,2:])
        mu=(f*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        mx=f.masked_fill(mask[...,None]==0,-10).amax(1)
        ctx=torch.cat([mu,mx],1)
        b=self.unary(torch.cat([f,ctx[:,None].expand(-1,f.shape[1],-1)],2)).squeeze(-1)
        i,j=self.endpoints
        u,v=f[:,i],f[:,j]
        e=torch.cat([abs(u-v),u+v,self.same[None,:,None].expand(len(x),-1,-1)],2)
        w=self.edge(e).squeeze(-1)/mask.sum(1,keepdim=True).clamp(min=1).sqrt()
        logits,z=self.partition(b,w,mask)
        empty=self.null(torch.cat([ctx,prior[:,None],torch.log1p(mask.sum(1,keepdim=True))],1)).flatten()
        missing=torch.logaddexp(empty,z)
        logit=prior-missing
        return logit,logits,empty-z
def objective85(m,u,p,y):
    s,logits,e=m(u,p)
    g=u[:,:,:m.per,1].reshape(len(u),-1)>.5
    ix=(g.long()*(1<<torch.arange(g.shape[1],device=u.device))).sum(1)
    ce=F.cross_entropy(logits,(ix-1).clamp(min=0),reduction='none')
    aux=F.binary_cross_entropy_with_logits(e,(ix==0).float(),reduction='none')
    target=F.binary_cross_entropy_with_logits(s,y)
    return target+.2*((aux+.4*ce*(ix>0))*(1-y)).mean()
@torch.no_grad()
def prior85(seed,data):
    m=Temporal76(95).cuda().eval()
    m.load_state_dict(torch.load(R/f'net76_{seed}_7.pt',weights_only=True))
    return torch.cat([m(*(v.float() for v in b))[0] for b in zip(*(u.split(512) for u in data))])
def fit85():
    x,h,z,span,sc,norm=new_data83(34)
    v=(*view73(VALID,sc),pack76(VALID,norm)[0])
    y,d=panel(VALID)[2:4]
    base=score83()
    active=np.load(R/'cold64.npy')>=-2
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        prior=prior85(seed,(x,h,z))
        q=prior85(seed,v)
        m=Partition85().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.05)
        out=[]
        for epoch in range(13):
            if epoch==9:opt.param_groups[0]['lr']=.0005
            m.train()
            for j in torch.randperm(len(x),device='cuda').split(640):
                loss=objective85(m,x[j].float(),prior[j],(j%2==0).float())
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
            if epoch in (5,9,12):
                m.eval()
                with torch.no_grad():
                    pred=torch.cat([m(a.float(),p)[0]-p for a,p in zip(v[0].split(512),q.split(512))])
                    out.append(pred.cpu().numpy())
                torch.save(m.state_dict(),R/f'ising85_{seed}_{epoch}.pt')
        runs.append(out)
        np.savez_compressed(R/'dev85.npz',scores=runs)
        gain=np.mean(runs,(0,1))
        print(seed,[metric(y,d,base+w*active*gain) for w in (.3,.7,1.)],flush=True)
if __name__=='__main__':fit85()

