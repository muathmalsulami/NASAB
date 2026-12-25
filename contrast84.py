from expanded83 import *
def join84():
    ex=new_data83(34)
    a,h,sc=training73()
    z,norm=pack76([f'train{j}' for j in range(34)],ex[-1])
    gap=torch.as_tensor(np.digitize(chronology76(np.load(R/'cadence69.npy')),[2,4,9]),device='cuda')
    src=(a,h,z,gap)
    return tuple(torch.cat([u,v]) for u,v in zip(src,ex[:4])),sc,norm
def pairs84():
    rows=[]
    versions={}
    for f in ('large52','extra83'):
        for line in (R/f'{f}.jsonl').read_text(encoding='utf8').splitlines():
            name,cases=json.loads(line)
            for pair,hist,ids in cases:
                for gap in (1,2):
                    changes=tuple(b!=c for b,c in zip(hist[1],hist[gap]))
                    j=len(rows)
                    rows.append(changes)
                    for k,changed in enumerate(changes):
                        key=(name,ids[0],pair[k],hist[gap][k])
                        versions.setdefault(key,[]).append(j*2+k)
    nxt=np.arange(len(rows)*2)
    for v in versions.values():nxt[v]=np.roll(v,-1)
    return torch.as_tensor(np.array(rows),device='cuda'),torch.as_tensor(nxt.reshape(-1,2),device='cuda')
class Contrast84(Temporal76):
    def __init__(self):
        super().__init__(95)
        self.proj=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,32))
        self.arm=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Dropout(.14),nn.Linear(64,2))
        self.adapt=nn.Linear(4,2)
        nn.init.zeros_(self.adapt.weight)
        nn.init.zeros_(self.adapt.bias)
    def forward(self,x,h,z):
        cached=[]
        handle=self.edit.inner.register_forward_hook(lambda m,inp,out:cached.append((inp[0],out)))
        try:_,logits,duration=super().forward(x,h,z)
        finally:handle.remove()
        joined,hidden=cached[0]
        mask=x[...,0:1]
        def pool(v):return torch.cat([(v*mask).sum(2)/mask.sum(2).clamp(min=1),v.masked_fill(mask==0,-6).amax(2)],2)
        vector=torch.cat([pool(joined[...,:32]),pool(hidden)],2)
        arms=self.arm(torch.cat([vector,vector.flip(1)],2))
        correction=self.adapt(torch.cat([arms.amax(1),arms.mean(1)],1))
        logits=logits+correction[:,None]
        score=logits.logsumexp(1)
        return score[:,0]-score[:,1],logits,duration,self.proj(vector),arms,self.edit.reconstruct(hidden).squeeze(-1)
def pre84(m,batch,j,labels,nxt,strength):
    x,h,z,span=batch
    pos=nxt[j].flatten()
    indices=torch.cat([j,pos//2])
    u=x[indices].float()
    score,order,duration,emb,arms,patch=m(u,h[indices],z[indices])
    paired=emb[len(j):][torch.arange(len(pos),device=x.device),pos%2]
    emb=F.normalize(emb[:len(j)].flatten(0,1),dim=1)
    paired=F.normalize(paired,dim=1)
    distinct=pos!=2*j.repeat_interleave(2)+torch.arange(len(pos),device=x.device)%2
    affinity=emb@paired.T/.15
    same=(pos[:,None]==pos[None])
    mask=~torch.eye(len(pos),device=x.device,dtype=torch.bool)
    contrast=F.cross_entropy(affinity.masked_fill(same&mask,-1e4),torch.arange(len(pos),device=x.device),reduction='none')
    target=labels[indices]
    bce=F.binary_cross_entropy_with_logits
    main=bce(score,(indices%2==0).float())
    gap=F.cross_entropy(duration.flatten(0,1),span[indices].flatten())
    time=F.cross_entropy(order.flatten(1),indices%2)
    aux=bce(arms[:,:,0],target.float())
    weak=bce(patch,u[...,1].clamp(0,1),reduction='none')
    loss=main+.35*aux+.35*gap+.12*time+.3*(weak*u[...,0]).sum()/u[...,0].sum().clamp(min=1)
    return loss+strength*(contrast*distinct).sum()/distinct.sum().clamp(min=1)
def fit84():
    data,sc,norm=join84()
    labels,nxt=pairs84()
    assert len(data[0])==len(labels) and not labels[::2].any() and labels[1::2].any(1).all()
    valid=(*view73(VALID,sc),pack76(VALID,norm)[0])
    train=(*view73(TRAIN,sc),pack76(TRAIN,norm)[0])
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    base=score83()
    active=np.load(R/'cold64.npy')>=-2
    ref=np.load(R/'dev76.npz')['scores'][:,1:].mean((0,1))
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=Contrast84().cuda()
        info=m.load_state_dict(torch.load(R/f'net76_{seed}_7.pt',weights_only=True),strict=False)
        assert not info.unexpected_keys
        opt=torch.optim.AdamW(m.parameters(),lr=.00045)
        pred=[]
        for epoch in range(15):
            if epoch==6:opt=torch.optim.AdamW(m.parameters(),lr=.0004)
            m.train()
            if epoch<6:indices=torch.randperm(len(labels),device='cuda')[:90000].split(320)
            else:indices=torch.randperm(len(truth),device='cuda').split(768)
            for j in indices:
                if epoch<6:loss=pre84(m,data,j,labels,nxt,.04)
                else:
                    score=m(*(a[j].float() for a in train))[0]
                    loss=F.binary_cross_entropy_with_logits(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,6,9,14):
                m.eval()
                with torch.no_grad():
                    pred.append(torch.cat([m(*(v.float() for v in b))[0] for b in zip(*(a.split(512) for a in valid))]).cpu().numpy())
                torch.save(m.state_dict(),R/f'net84_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev84.npz',scores=runs)
        v=np.mean(runs,0)
        print(seed,[metric(y,d,base+.7*active*(s-ref)) for s in (v[0],v[1:].mean(0))],flush=True)
if __name__=='__main__':fit84()

