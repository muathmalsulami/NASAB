from trial43 import *
from network41 import torch,nn,F

def packed(tags,sc=None):
    parts=[]
    for t in tags:
        with np.load(R/f'style44_{t}.npz') as z:parts.append((z['size'],z['data']))
    n,h=map(np.concatenate,zip(*parts))
    if sc is None:sc=StandardScaler().fit(h[:,2:])
    keys=np.repeat(np.arange(len(n)),n)
    bit=h[:,0].astype(int)
    ix=2*keys+bit
    assert (ix[1:]>=ix[:-1]).all()
    cnt=np.bincount(ix,minlength=len(n)*2)
    j=np.arange(len(h))-np.repeat(cnt.cumsum()-cnt,cnt)
    out=torch.zeros((len(n)*2,12,100))
    out[ix,j,0]=1
    out[ix,j,1]=torch.tensor(h[:,1],dtype=torch.float32)
    out[ix,j,2:]=torch.tensor(sc.transform(h[:,2:].astype('f')).clip(-5,5))
    return out.view(-1,2,12,100),sc
class Affinity(nn.Module):
    def __init__(self,w=32):
        super().__init__()
        def mlp(a,b):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Dropout(.12),nn.Linear(b,b),nn.SiLU())
        self.encode=mlp(98,w)
        self.local=mlp(5*w,w)
        self.hidden=nn.Linear(w,1)
        self.predict=nn.Sequential(mlp(8*w,w),nn.Linear(w,1))
    def forward(self,X):
        mask=X[:,:,:,0,None]
        def summary(x):
            avg=(x*mask).sum(2)/mask.sum(2).clamp(min=1)
            mx=x.masked_fill(mask==0,-5).amax(2)
            return torch.cat([avg,mx],-1)
        x=self.encode(X[:,:,:,2:])
        g=summary(x)
        v=torch.cat((g,g.flip(1)),-1).unsqueeze(2).expand(-1,-1,x.size(2),-1)
        h=self.local(torch.cat((x,v),-1))
        joint=torch.cat([g,summary(h)],-1)
        return self.predict(torch.cat((joint.mean(1),joint.amax(1)),-1)).flatten(), self.hidden(h).squeeze(-1)
def fit(seed,z,dev,epochs=9):
    torch.manual_seed(seed)
    m=Affinity()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    criterion=F.binary_cross_entropy_with_logits
    for e in range(epochs):
        m.train()
        for j in torch.randperm(len(z)//2).split(160):
            x=z[(j[:,None]*2+torch.arange(2)).flatten()]
            width=max(1,int(x[...,0].sum(2).max()))
            x=x[:,:,:width]
            s,h=m(x)
            loss=criterion(s,(torch.arange(len(x))%2==0).float())
            loss=loss+.2*F.softplus(s[1::2]-s[::2]).mean()
            mask=x[...,0]
            aux=criterion(h,x[...,1].clamp(0,1),reduction='none')
            loss=loss+.5*((aux*mask).sum((1,2))/mask.sum((1,2)).clamp(min=1)).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if e==5:opt.param_groups[0]['lr']=.0008
    with torch.inference_mode():
        m.eval()
        torch.save(m.state_dict(),R/f'net44_{seed}.pt')
        return torch.cat([m(batch)[0] for batch in dev.split(512)]).numpy()
if __name__=='__main__':
    v,k,a,b,_,_=panel(VALID)
    z,sc=packed(['clean'])
    dev,_=packed(VALID,sc)
    assert (dev[...,0]*dev[...,1]).max()<=0
    print(z.shape,dev.shape,flush=True)
    x,h,y,d,_,_=panel(TRAIN)
    with threadpool_limits(1):
        base=scores(x,y,d,v)[-1]
    runs=[]
    for t in range(3):
        score=fit(301+t,z,dev)
        runs.append(score)
        s=np.mean(runs,0)
        np.savez_compressed(R/'dev44.npz',scores=runs,base=base)
        print(t,[metric(a,b,base+w*s) for w in (0,.15,.35,.6,1)],metric(a,b,s),flush=True)

