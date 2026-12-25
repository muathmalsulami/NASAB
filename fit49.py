from train44 import *
import json
torch.set_float32_matmul_precision("high")
def read49(t):
    with np.load(R/f'style44_{t}.npz') as z,np.load(R/f'syntax49_{t}.npz') as f:
        np.testing.assert_array_equal(z['size'],f['size'])
        np.testing.assert_array_equal(z['data'][:,0],f['data'][:,0])
        return z['size'],np.c_[z['data'],f['data'][:,1:]]
def pack49(tags,sc=None):
    n,h=map(np.concatenate,zip(*(read49(t) for t in tags)))
    if sc is None:sc=StandardScaler().fit(h[:,2:])
    ix=np.repeat(np.arange(len(n)),n)*2+h[:,0].astype(int)
    cnt=np.bincount(ix,minlength=len(n)*2)
    assert cnt.max()<=12 and (np.diff(ix)>=0).all()
    j=np.arange(len(h))-np.repeat(cnt.cumsum()-cnt,cnt)
    out=np.zeros((len(n)*2,12,h.shape[1]),np.float32)
    out[ix,j,0]=1
    out[ix,j,1]=h[:,1]
    out[ix,j,2:]=sc.transform(h[:,2:].astype('f')).clip(-5,5)
    return torch.as_tensor(out.reshape(len(n),2,12,h.shape[1]),device='cuda'),sc
class HunkNet(nn.Module):
    def __init__(self,d,w):
        super().__init__()
        def mlp(a,b):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Dropout(.15),nn.Linear(b,b),nn.SiLU())
        self.inp=mlp(d,w)
        self.inner=mlp(5*w,w)
        self.reconstruct=nn.Linear(w,1)
        self.dirty=nn.Sequential(mlp(w*4,w),nn.Linear(w,1))
        self.read=nn.Sequential(mlp(w*8,w),nn.Linear(w,1))
    def forward(self,x):
        mask=x[...,0:1]
        def pool(z):
            return torch.cat([(z*mask).sum(2)/mask.sum(2).clamp(min=1),z.masked_fill(mask==0,-6).amax(2)],2)
        u=self.inp(x[...,2:])
        v=pool(u)
        h=self.inner(torch.cat((u,torch.cat([v,v.flip(1)],2)[:,:,None].expand(-1,-1,x.shape[2],-1)),-1))
        j=torch.cat([v,pool(h)],2)
        return (self.read(torch.cat((j.mean(1),j.amax(1)),1)).flatten(),self.dirty(j).squeeze(-1),self.reconstruct(h).squeeze(-1))
def train49(x,v,seed,weight=.5):
    torch.manual_seed(seed)
    model=HunkNet(x.shape[-1]-2,48).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    out=[]
    for e in range(14):
        model.train()
        for idx in torch.randperm(len(x)//2,device=x.device).split(320):
            i=(idx[:,None]*2+torch.arange(2,device=x.device)).flatten()
            u=x[i]
            s,f,h=model(u)
            valid=u[...,0]
            target=u[...,1].clamp(0,1)
            patch=F.binary_cross_entropy_with_logits(h,target,reduction='none')
            side=F.binary_cross_entropy_with_logits(f,target.amax(2))
            aux=side+((patch*valid).sum((1,2))/valid.sum((1,2)).clamp(min=1)).mean()
            base=F.binary_cross_entropy_with_logits(s,(i%2==0).float())
            rank=F.softplus(s[1::2]-s[::2]).mean()
            loss=base+weight*aux+.2*rank
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if e==8:opt.param_groups[0]['lr']=.0005
        if e in (5,9,13):
            model.eval()
            with torch.inference_mode():out.append(torch.cat([model(t)[0] for t in v.split(512)]).cpu().numpy())
    torch.save(model.state_dict(),R/f'net49_{seed}.pt')
    return out
if __name__=='__main__':
    x,sc=pack49(['clean'])
    v,_=pack49(VALID,sc)
    assert (v[...,1]*v[...,0]).sum()==-v[...,0].sum()
    _,_,y,d,_,_=panel(VALID)
    base=np.load(R/'dev44.npz')['base']
    runs=[]
    for i,w in enumerate((.5,.1,0.,.3,.5,.1)):
        runs.append(train49(x,v,509+i,w))
        h=np.mean(runs,(0,1))
        print(i,[metric(y,d,base+z*h) for z in (.12,.25,.4,.55)],metric(y,d,h),flush=True)
        np.savez_compressed(R/'dev49.npz',scores=runs)
