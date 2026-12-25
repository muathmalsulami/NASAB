from train46 import *
from clock37 import PATHS
from dev40 import EDGES
def evidence(raw,trees):
    v=raw[:,:,0:8];w=raw[:,:,8:16]
    codes=raw[:,:,16:]
    count=trees[:,:60].reshape(-1,10,6)
    gram=trees[:,60:].reshape(-1,10,10)
    base=np.concatenate([v+w,abs(v-w),codes,np.log1p(count)],-1)
    rows=[]
    for p in PATHS:
        links=[]
        for j,k in ((0,1),(0,2),(0,3),(1,2),(2,3),(1,3)):
            i=p[j];u=p[k]
            union=count[:,i,0]+count[:,u,0]-gram[:,i,u]
            diff=np.abs(v[:,i,:4]-v[:,u,:4])+np.abs(w[:,i,:4]-w[:,u,:4])
            links.append(np.c_[np.log1p(gram[:,i,u]),gram[:,i,u]/(1+union),np.log1p(count[:,i,0]-gram[:,i,u]),
                             np.log1p(count[:,u,0]-gram[:,i,u]),diff])
        x=base[:,p,:]
        rows.append(np.concatenate([x.reshape(len(x),-1),x[:,0]-x[:,1:].mean(1),*links],1))
    return np.stack(rows,1).astype('f')
def view48(tags):
    raw=[];trees=[]
    for t in tags:
        with np.load(R/f'graphs41_{t}.npz') as z:
            raw.append(z['raw']);trees.append(z['trees'])
    return evidence(np.concatenate(raw),np.concatenate(trees))
def fit48(z,v,seed,aux):
    torch.manual_seed(seed)
    m=nn.Sequential(nn.Linear(z.shape[2],128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,48),nn.SiLU(),nn.Linear(48,2)).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.05)
    scores=[]
    for epoch in range(16):
        m.train()
        for j in torch.randperm(len(z)//2,device='cuda').split(512):
            idx=(j[:,None]*2+torch.arange(2,device='cuda')).flatten()
            logits=m(z[idx])
            pooled=logits.logsumexp(1)
            s=(pooled[:,0]-pooled[:,1]).reshape(-1,2)
            clean=F.softplus(-s[:,0])+F.softplus(s[:,1])
            rank=F.softplus(s[:,1]-s[:,0])
            order=-F.log_softmax(logits.flatten(1),1)[torch.arange(len(idx),device='cuda'),idx%2].mean()
            loss=(clean*.5+rank*.12).mean()+aux*order
            opt.zero_grad();loss.backward();opt.step()
        if epoch==10:opt.param_groups[0]['lr']=.0005
        if epoch in (5,10,15):
            m.eval()
            with torch.no_grad():
                h=m(v).logsumexp(1)
                scores.append((h[:,0]-h[:,1]).cpu().numpy())
    return scores
if __name__=='__main__':
    with np.load(R/'windows48.npz') as z:x=evidence(z['raw'],z['trees'])
    u=view48(VALID)
    mu=x.mean((0,1));sd=x.std((0,1)).clip(.001)
    x,u=[torch.as_tensor(((v-mu)/sd).clip(-5,5),device='cuda') for v in (x,u)]
    _,_,a,b,_,_=panel(VALID)
    with np.load(R/'dev44.npz') as z:s=z['base']+.25*z['scores'].mean(0)
    runs=[]
    for i,aux in enumerate((1.,0.,.25,1.,.25,1.)):
        runs.append(fit48(x,u,123+i,aux))
        t=np.mean(runs,axis=(0,1))
        print(i,[metric(a,b,s+w*t) for w in (-.1,.15,.35,.6)],metric(a,b,t),flush=True)
        np.savez_compressed(R/'dev48.npz',scores=runs)
