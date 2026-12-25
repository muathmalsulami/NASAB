from replay87 import *
def encode87(x,primary):
    a=x[...,1];b=x[...,2]
    delta=b-a;size=np.abs(delta)
    growth=delta/(1+a+b)
    features=[np.log1p(a),np.log1p(b),np.log1p(size),growth,np.sign(delta),size==0,size<=3,
              np.abs(growth)<.01,np.abs(growth)>.3,np.log1p(size)/(1+np.log1p(a+b)),np.log1p(a+b)]
    for d in [primary.min(1),primary.max(1),primary.mean(1)]:
        val=np.log1p(size)-d[:,None,None]
        features.extend([val,np.abs(val),np.abs(val)<.03])
    return np.concatenate([x[...,3:10],np.stack(features,-1)],-1)
def dataset87(tags,sc=None):
    x,p=size87(tags)
    primary=np.concatenate([np.load(R/f'frame52_{int(t[5:]):03d}.npz' if str(t).startswith('train') else R/f'graphs41_{t}.npz')['raw'][:,0,[3,11]] for t in tags])
    mask=(x[...,0]>0)
    summary=encode87(x,primary)
    if sc is None:sc=StandardScaler().fit(summary[mask])
    data=np.zeros_like(summary)
    data[mask]=sc.transform(summary[mask]).clip(-5,5)
    return torch.as_tensor(data,dtype=torch.float32,device='cuda'),torch.as_tensor(mask,device='cuda'),sc
class Sizes87(nn.Module):
    def __init__(self):
        super().__init__()
        def net(i,o):
            return nn.Sequential(nn.Linear(i,48),nn.SiLU(),nn.Dropout(.14),nn.Linear(48,o))
        self.profile=net(27,16)
        self.affinity=net(16+32,16)
        self.score=net(32+32+2,1)
    def forward(self,x,mask,p):
        def pool(z):
            return torch.cat([(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1),z.masked_fill(~mask[...,None],-5).amax(1)],-1)
        x=x.flatten(1,2)
        mask=mask.flatten(1)
        h=self.profile(x)
        f=pool(h)
        g=pool(self.affinity(torch.cat([h,f[:,None].expand(-1,x.shape[1],-1)],2)))
        score=self.score(torch.cat([f,g,p[:,None].clamp(-4,4),mask.sum(1,keepdim=True).log1p()],1))
        return score.flatten()*mask.any(1)
def run87():
    x,m,sc=dataset87([f'train{i}' for i in range(34)])
    np.savez(R/'norm87.npz',mu=sc.mean_,std=sc.scale_)
    v,h,_=dataset87(VALID,sc)
    cache=np.load(R/'counter70.npz')
    p,q=[torch.tensor(cache[k][:,0],device='cuda') for k in ('train','dev')]
    replay=[np.load(R/f'replay87_{b}.npz') for b in (False,True)]
    masks=[h&torch.as_tensor(z['seen'],device='cuda')[:,:,None] for z in replay]
    y,d=panel(VALID)[2:4]
    runs=[]
    for seed in range(4):
        torch.manual_seed(seed+870)
        model=Sizes87().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        series=[]
        for epoch in range(13):
            model.train()
            for j in torch.randperm(len(x),device='cuda').split(768):
                use=m[j].clone()
                use[:,1]&=((torch.rand(len(j),device='cuda')<.5)|(use[:,0].sum(1)<2))[:,None]
                delta=model(x[j],use,p[j])
                loss=F.binary_cross_entropy_with_logits(p[j]+delta,(j%2==0).float())
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,9,12):
                model.eval()
                with torch.no_grad():
                    series.append([torch.cat([model(a,b,c) for a,b,c in zip(v.split(512),mask.split(512),q.split(512))]).cpu().numpy() for mask in masks])
                torch.save(model.state_dict(),R/f'sizes87_{seed}_{epoch}.pt')
        runs.append(series)
        np.savez_compressed(R/'dev87.npz',scores=runs)
        for de,f in zip(np.mean(runs,(0,1)),replay):
            base=f['base']+.75*f['delta']
            print(seed,[metric(y,d,base+w*de) for w in (.3,.7,1.2)],flush=True)
if __name__=='__main__':run87()

