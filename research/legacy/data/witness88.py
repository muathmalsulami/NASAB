from fit87 import *
class Evidence88(nn.Module):
    def __init__(self):
        super().__init__()
        def net(a,b):return nn.Sequential(nn.Linear(a,64),nn.SiLU(),nn.Dropout(.16),nn.Linear(64,b))
        self.shape=net(27,32)
        self.aux=net(224,32)
        self.prior=net(24,16)
        self.gate=net(32+32+16+2,24)
        self.role=net(24+48,3)
        self.read=net(48+6+1,1)
    def forward(self,s,valid,base,extra,bought,catalogue):
        # First two paths in each region correspond to content candidates.
        b=len(s)
        e=extra.view(b,2,2,224)
        m=bought.reshape(b,2,2,1)
        u=F.pad(self.aux(e)*m,(0,0,0,22))
        prior=F.pad(self.prior(catalogue.reshape(b,2,2,24))*catalogue[:,:,0].reshape(b,2,2,1),(0,0,0,22))
        status=F.pad(m.float(),(0,0,0,22))
        z=self.gate(torch.cat([self.shape(s),u,prior,status,base[:,None,None,None].expand(-1,2,24,1)],3))
        def pool(x):
            mask=valid[...,None]
            return torch.cat([(x*mask).sum((1,2))/mask.sum((1,2)).clamp(min=1),x.masked_fill(~mask,-6).amax((1,2))],1)
        r=pool(z)
        role=self.role(torch.cat([z,r[:,None,None].expand(-1,2,24,-1)],3))
        delta=self.read(torch.cat([r,pool(role.softmax(-1)),base[:,None]],1)).flatten()
        return delta*valid.any((1,2)),role
def targets88(x):
    # Match changed files across training-only direct and skipped panels by Q size and role.
    direct=x[::2];skipped=x[1::2]
    labels=np.full(x.shape[:3],-1,int)
    labels[::2]=np.where(direct[...,0],0,-1)
    for i,j in enumerate(range(1,len(x),2)):
        a,b=direct[i].reshape(-1,11),skipped[i].reshape(-1,11)
        index={}
        for row in a[a[:,0]>0]:
            index.setdefault((row[2],*row[4:]),[]).append(row[1])
        for k in np.flatnonzero(b[:,0]):
            row=b[k]
            if row[2]<=0:continue
            pairs=index.get((row[2],*row[4:]),[])
            if not pairs and a[:,0].sum()<24:labels[j,k//24,k%24]=1
            elif len(pairs)==1:labels[j,k//24,k%24]=0 if row[1]==pairs[0] else 2
    return labels
def data88(tags,stats=None):
    raw=support(tags)
    z,m,sc=dataset87(tags,None if stats is None else stats[0])
    e,ok,norm=pack63(raw,None if stats is None else stats[1])
    meta=torch.tensor(catalog(tags),device='cuda')
    if stats is None:
        x,_=size87(tags)
        lab=targets88(x)
        y=raw[:,:,1].reshape(-1,2,2)
        good=y>=0
        lab[:,:,:2][good]=y[good]
        lab=torch.tensor(lab,device='cuda')
    else:
        assert (raw[:,:,1]==-1).all()
        lab=None
    return (z,m,e,ok,meta),lab,(sc,norm)
def fit88():
    tags=[f'train{j}' for j in range(34)]
    train,labels,stats=data88(tags)
    valid,_,_=data88(VALID,stats)
    qz,qm,qe,qok,qmeta=valid
    cache=np.load(R/'counter70.npz')
    assert cache['cap82']
    p,q=[torch.tensor(cache[k][:,0],device='cuda') for k in ('train','dev')]
    replay=np.load(R/'replay87_False.npz')
    bought=torch.as_tensor(replay['paid'],device='cuda')&qok
    seen=torch.as_tensor(replay['seen'],device='cuda')
    qm=qm&seen[:,:,None]
    y,d=panel(VALID)[2:4]
    runs=[]
    for seed in range(4):
        torch.manual_seed(seed+880)
        model=Evidence88().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        series=[]
        for epoch in range(12):
            if epoch==8:opt.param_groups[0]['lr']=.0005
            model.train()
            for j in torch.randperm(len(p),device='cuda').split(512):
                z,m,e,ok,meta=[a[j] for a in train]
                m[:,1]&=((torch.rand(len(j),device='cuda')<.25)|(meta[:,:2,0].sum(1)<2))[:,None]
                use=draw(ok&m[:,:,:2].reshape(-1,4))
                delta,role=model(z,m,p[j],e,use,meta)
                mask=m&(labels[j]>=0)
                aux=F.cross_entropy(role[mask],labels[j][mask])
                loss=F.binary_cross_entropy_with_logits(p[j]+delta,(j%2==0).float())+.45*aux
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (4,7,11):
                model.eval()
                with torch.no_grad():
                    gain=torch.cat([model(*batch)[0] for batch in zip(*(v.split(512) for v in (qz,qm,q,qe,bought,qmeta)))])
                    series.append(gain.cpu().numpy())
                torch.save(model.state_dict(),R/f'evidence88_{seed}_{epoch}.pt')
        runs.append(series)
        np.savez_compressed(R/'dev88.npz',scores=runs)
        gain=np.mean(runs,(0,1))
        base=replay['base']+.75*replay['delta']
        print(seed,[metric(y,d,base+w*gain) for w in (.15,.35,.55)],flush=True)
if __name__=='__main__':fit88()
