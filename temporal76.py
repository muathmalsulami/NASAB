from learn73 import *
from clock37 import PATHS,EDGES

def chronology76(gaps):
    time=np.c_[np.zeros(len(gaps),int),gaps.cumsum(1)]
    steps=np.stack([time[:,:5],time[:,[0,2,3,4,5]]],1).reshape(-1,5)
    return np.stack([steps[:,j]-steps[:,i] for i,j in EDGES],1)
def pack76(tags,sc=None):
    data=[]
    for tag in tags:
        z=np.load(R/f'episodes76_{tag}.npz')['x'].astype('f')
        file=R/f'frame52_{int(tag[5:]):03d}.npz' if str(tag).startswith('train') else R/f'graphs41_{tag}.npz'
        with np.load(file) as g:
            a=g['raw']
            b=np.log1p(g['trees'][:,:60].reshape(len(z),10,6))
        assert np.all((z[:,:,0]==0)==((a[:,:,0]+a[:,:,8])==0))
        data.append(np.concatenate([z,b,a[:,:,:8]+a[:,:,8:16],abs(a[:,:,:8]-a[:,:,8:16]),a[:,:,16:]],2))
    arr=np.concatenate(data)
    if sc is None:sc=(arr.mean((0,1)),arr.std((0,1)).clip(.01))
    return torch.as_tensor(((arr-sc[0])/sc[1]).clip(-5,5),device='cuda',dtype=torch.float32),sc

class Temporal76(PathHunks):
    def __init__(self,d):
        super().__init__(197,203)
        self.encoder=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,24),nn.SiLU())
        self.interval=nn.Sequential(nn.Linear(72,48),nn.SiLU(),nn.Linear(48,4))
        self.patch=nn.Sequential(nn.Linear(28*4+32,64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,32))
        nn.init.zeros_(self.patch[-1].weight)
        nn.init.zeros_(self.patch[-1].bias)
        self.register_buffer('paths',torch.tensor(PATHS))
    def forward(self,x,h,z):
        f=self.encoder(z)
        refs=f[:,4:]
        def spread(a):return a[:,None].expand_as(f)
        duration=self.interval(torch.cat([f,spread(refs.mean(1)),spread(refs.amax(1))],2))
        summary=torch.cat([f,duration],2)[:,self.paths].flatten(2)
        route=self.route(h)
        correction=self.patch(torch.cat([route,summary],2))
        e=self.edit
        mask=x[...,0:1]
        def pool(v):
            return torch.cat([(v*mask).sum(2)/mask.sum(2).clamp(min=1),v.masked_fill(mask==0,-6).amax(2)],2)
        u=e.inp(x[...,2:])
        v=pool(u)
        hidden=e.inner(torch.cat([u,torch.cat([v,v.flip(1)],2)[:,:,None].expand(-1,-1,x.shape[2],-1)],-1))
        j=torch.cat([v,pool(hidden)],2)
        code=self.gate(torch.cat([j.mean(1),j.amax(1)],1))
        logits=self.joint(torch.cat([route+correction,code[:,None].expand(-1,6,-1)],2))
        score=logits.logsumexp(1)
        return score[:,0]-score[:,1],logits,duration
def fit76():
    x,h,sc=training73()
    z,norm=pack76([f'train{i}' for i in range(34)])
    np.savez(R/'norm76.npz',mean=norm[0],std=norm[1])
    gaps=chronology76(np.load(R/'cadence69.npy'))
    span=torch.as_tensor(np.digitize(gaps,[2,4,9]),device='cuda',dtype=torch.long)
    valid=(*view73(VALID,sc),pack76(VALID,norm)[0])
    train=(*view73(TRAIN,sc),pack76(TRAIN,norm)[0])
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    base=np.load(R/'policy70_False_0.npz')['pred']
    active=np.load(R/'cold64.npy')>=-2
    ref=np.load(R/'dev59.npz')['scores'][0].mean((0,1))
    bce=F.binary_cross_entropy_with_logits
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=Temporal76(z.shape[-1]).cuda()
        w=torch.load(R/f'net73_{seed}_8.pt',weights_only=True)
        info=m.load_state_dict(w,strict=False)
        assert not info.unexpected_keys and all(k.startswith(('encoder','interval','patch','paths')) for k in info.missing_keys)
        opt=torch.optim.AdamW([dict(params=[v for k,v in m.named_parameters() if k in w],lr=.00005),dict(params=[v for k,v in m.named_parameters() if k not in w],lr=.002)])
        pred=[]
        for epoch in range(17):
            if epoch==8:opt=torch.optim.AdamW(m.parameters(),lr=.0004)
            m.train()
            for j in torch.randperm(len(x) if epoch<8 else len(truth),device='cuda').split(768):
                if epoch<8:
                    score,order,duration=m(x[j].float(),h[j],z[j])
                    aux=F.cross_entropy(duration.flatten(0,1),span[j].flatten())
                    loss=bce(score,(j%2==0).float())+.15*F.cross_entropy(order.flatten(1),j%2)+.55*aux
                else:
                    score,_,_=m(*(a[j].float() for a in train))
                    loss=bce(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (7,8,11,16):
                m.eval()
                with torch.no_grad():
                    pred.append(torch.cat([m(*(v.float() for v in b))[0] for b in zip(*(u.split(512) for u in valid))]).cpu().numpy())
                torch.save(m.state_dict(),R/f'net76_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev76.npz',scores=runs)
        v=np.mean(runs,0)
        print(seed,[metric(y,d,base+.7*active*(a-ref)) for a in (v[0],v[1:].mean(0))],flush=True)
if __name__=='__main__':fit76()
