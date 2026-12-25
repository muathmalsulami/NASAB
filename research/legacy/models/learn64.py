from policy64 import *
class Residual63(PathHunks):
    def __init__(self):
        super().__init__(155,203)
        def net(a,b):return nn.Sequential(nn.Linear(a,64),nn.SiLU(),nn.Dropout(.16),nn.Linear(64,b))
        self.encoding=net(224,32)
        self.ante=net(96+9,3)
        self.post=net(96+32,3)
        self.delta=net(96+32+3,1)
    def forward(self,x,h,extra):
        e=self.edit
        mask=x[...,0:1]
        def pool(z):
            return torch.cat([(z*mask).sum(2)/mask.sum(2).clamp(min=1),z.masked_fill(mask==0,-6).amax(2)],2)
        u=e.inp(x[...,2:])
        v=pool(u)
        hunk=e.inner(torch.cat([u,torch.cat([v,v.flip(1)],2)[:,:,None].expand(-1,-1,x.shape[2],-1)],-1))
        j=torch.cat([v,pool(hunk)],2)
        z=self.gate(torch.cat([j.mean(1),j.amax(1)],1))
        route=self.route(h)
        context=torch.cat([route,z[:,None].expand(-1,6,-1)],2)
        logits=self.joint(context)
        score=logits.logsumexp(1)
        base=score[:,0]-score[:,1]
        w=logits.logsumexp(2).softmax(1)
        core=(w.unsqueeze(2)*context).sum(1).unsqueeze(1).expand(-1,extra.shape[1],-1)
        embeds=self.encoding(extra)
        pre=self.ante(torch.cat((core,extra[:,:,:9]),2))
        post=self.post(torch.cat((core,embeds),2))
        shift=post.log_softmax(2)-pre.log_softmax(2)
        gain=self.delta(torch.cat((core,embeds,shift),2)).squeeze(-1)
        return base,pre,post,gain,shift[...,0]
def pack63(s,sc=None):
    v=s[:,:,3:]
    if sc is None:sc=StandardScaler().fit(v[s[:,:,2]==1])
    z=sc.transform(v.reshape(-1,v.shape[-1])).reshape(v.shape).clip(-5,5)
    return torch.as_tensor(z,device='cuda'),torch.as_tensor(s[:,:,2]==1,device='cuda'),sc
def run63():
    a,n,h,g=load52(34)
    x,h,sc=pack52(a,n,h,scaler59())
    del a
    v,k=test52(VALID,sc)
    raw=np.concatenate([np.concatenate([np.load(R/f'{kind}_train{j}.npz')['x'] for j in range(34)]) for kind in ('support61','nested64')],1)
    labels=torch.as_tensor(raw[:,:,1],dtype=torch.long,device='cuda')
    r,mask,norm=pack63(raw)
    val=np.concatenate([np.concatenate([np.load(R/f'{kind}_{t}.npz')['x'] for t in VALID]) for kind in ('support61','nested64')],1)
    assert (val[:,:,1]==-1).all()
    t,ok,_=pack63(val,norm)
    _,_,y,d,_,_=panel(VALID)
    base=prior61()
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=Residual63().cuda()
        info=m.load_state_dict(torch.load(R/f'net52_{seed}_12.pt',weights_only=True),strict=False)
        assert not info.unexpected_keys and all(name.startswith(('encoding','ante','post','delta')) for name in info.missing_keys)
        opt=torch.optim.AdamW([{'params':list(m.edit.parameters())+list(m.gate.parameters())+list(m.route.parameters())+list(m.joint.parameters()),'lr':.00015},
            {'params':list(m.encoding.parameters())+list(m.ante.parameters())+list(m.post.parameters())+list(m.delta.parameters()),'lr':.002}])
        out=[]
        for epoch in range(10):
            m.train()
            for j in torch.randperm(len(x),device='cuda').split(768):
                s,b,p,a,ratio=m(x[j].float(),h[j],r[j])
                use=mask[j]
                lab=labels[j]
                aux=F.cross_entropy(b[use],lab[use])+F.cross_entropy(p[use],lab[use])
                order=torch.rand_like(a).masked_fill(~use,5).argsort(1)[:,:2]
                gain=(a*use).gather(1,order).cumsum(1)
                target=(j%2==0).float()
                m0=F.binary_cross_entropy_with_logits(s,target)
                m1=F.binary_cross_entropy_with_logits(s[:,None]+gain,target[:,None].expand_as(gain))
                loss=m0+m1+.45*aux
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (4,7,9):
                m.eval()
                with torch.inference_mode():
                    parts=[]
                    for j in range(0,len(v),512):
                        l=slice(j,j+512)
                        s,b,p,a,ratio=m(v[l].float(),k[l],t[l])
                        parts.append(torch.stack([a,ratio],0)*ok[l])
                    out.append(torch.cat(parts,1).cpu().numpy())
        torch.save(m.state_dict(),R/f'net64_{seed}.pt')
        runs.append(np.mean(out,0))
        z=np.mean(runs,0)
        np.savez_compressed(R/'dev64.npz',scores=runs)
        print(seed,flush=True)
    evaluate64(z[0])
    evaluate64(z[1])
if __name__=='__main__':run63()
