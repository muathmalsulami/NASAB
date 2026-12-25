from joint49 import *
from trial43 import panel
from path48 import evidence,view48
from pathlib import Path
import json
def folds52(n=34):
    return [R/f'frame52_{i:03d}.npz' for i in range(n)]
def load52(n):
    features=[];nodes=[];sizes=[];groups=[]
    for path in folds52(n):
        with np.load(path) as z:
            features.append(evidence(z['raw'],z['trees']))
            nodes.append(z['data'])
            sizes.append(z['size'])
            groups.extend(z['groups'])
    h=np.concatenate(features)
    a=np.concatenate(nodes)
    sz=np.concatenate(sizes)
    assert len(groups)==len(h)==len(sz) and sz.sum()==len(a)
    assert groups[::2]==groups[1::2]
    return a,sz,h,np.array(groups)
def pack52(a,sz,h,sc=None):
    if sc is None:
        sc=(StandardScaler().fit(a[:,2:]),h.mean((0,1)),h.std((0,1)).clip(.001))
    norm,mu,sigma=sc
    route=torch.as_tensor(((h-mu)/sigma).clip(-5,5),device='cuda')
    ix=np.repeat(np.arange(len(sz)),sz)*2+a[:,0].astype(int)
    assert (np.diff(ix)>=0).all()
    cnt=np.bincount(ix,minlength=len(sz)*2)
    assert cnt.max()<=12
    j=np.arange(len(ix))-np.repeat(cnt.cumsum()-cnt,cnt)
    dense=np.zeros((len(sz)*2,12,a.shape[1]),np.float16)
    dense[ix,j,0]=1
    dense[ix,j,1]=a[:,1]
    for start in range(0,len(a),50000):
        b=slice(start,start+50000)
        dense[ix[b],j[b],2:]=norm.transform(a[b,2:].astype('f')).clip(-5,5)
    return torch.tensor(dense.reshape(-1,2,12,a.shape[1]),device='cuda'),route,sc
def test52(tags,sc):
    sz,a=map(np.concatenate,zip(*(read49(t) for t in tags)))
    assert np.all(a[:,1]==-1)
    return pack52(a,sz,view48(tags),sc)[:2]
def train52(x,h,v,k,seed,beta,epochs=13,save=False):
    torch.manual_seed(seed)
    m=PathHunks(x.shape[-1]-2,h.shape[-1]).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0025,weight_decay=.04)
    out=[]
    for epoch in range(epochs):
        m.train()
        for j in torch.randperm(len(x)//2,device='cuda').split(448):
            idx=(j[:,None]*2+torch.arange(2,device='cuda')).flatten()
            u=x[idx].float()
            score,logits,labels=m(u,h[idx])
            s=score.view(-1,2)
            main=F.binary_cross_entropy_with_logits(score,(idx%2==0).float())
            order=F.cross_entropy(logits.flatten(1),idx%2)
            rank=F.softplus(s[:,1]-s[:,0])
            valid=u[...,0]
            patches=F.binary_cross_entropy_with_logits(labels,u[...,1].clamp(0,1),reduction='none')
            aux=((patches*valid).sum((1,2))/valid.sum((1,2)).clamp(min=1)).mean()
            loss=main+beta*order+.35*aux+.18*rank.mean()
            opt.zero_grad();loss.backward();opt.step()
        if epoch==epochs-5:opt.param_groups[0]['lr']=.0005
        if epoch in (epochs//2,epochs-4,epochs-1):
            m.eval()
            with torch.inference_mode():out.append(torch.cat([m(v[i:i+512].float(),k[i:i+512])[0] for i in range(0,len(v),512)]).cpu().numpy())
            if save:torch.save(m.state_dict(),R/f'net52_{seed}_{epoch}.pt')
    return out
def run(n=34,count=4,epochs=13):
    a,sz,h,g=load52(n)
    print('pre',len(sz),len(set(g)),flush=True)
    x,h,sc=pack52(a,sz,h)
    v,k=test52(VALID,sc)
    _,_,y,d,_,_=panel(VALID)
    base=np.load(R/'profile50_4.npz')['scores'][-1]
    if n==34:
        norm,mu,sigma=sc
        np.savez(R/'scale52.npz',mu=mu,sigma=sigma,center=norm.mean_,scale=norm.scale_)
    runs=[]
    for i,w in enumerate((.3,0.,1.,.15)[:count]):
        runs.append(train52(x,h,v,k,702+i,w,epochs,n==34))
        val=np.mean(runs,(0,1))
        print(i,[metric(y,d,base+z*val) for z in (.12,.25,.4,.55)],metric(y,d,val),flush=True)
        np.savez_compressed(R/f'dev52_{n}.npz',scores=runs)
if __name__=='__main__':
    run(*(int(s) for s in sys.argv[1:]))
