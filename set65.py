from learn64 import *
class Set65(Residual63):
    def __init__(self):
        super().__init__()
        self.sethead=nn.Sequential(nn.Linear(96+2*36+1,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,3))
    def forward(self,x,h,extra,paid):
        hidden=[]
        hook=self.joint.register_forward_pre_hook(lambda m,args:hidden.append(args[0]))
        try:
            base,logits,_=PathHunks.forward(self,x,h)
        finally:hook.remove()
        context=(hidden[0]*logits.logsumexp(2).softmax(1).unsqueeze(2)).sum(1)
        core=context[:,None].expand(-1,extra.shape[1],-1)
        embeds=self.encoding(extra)
        pre=self.ante(torch.cat((core,extra[:,:,:9]),2))
        post=self.post(torch.cat((core,embeds),2))
        shift=post.log_softmax(2)-pre.log_softmax(2)
        raw=self.delta(torch.cat((core,embeds,shift),2))
        vals=torch.cat([embeds,shift,raw],2).masked_fill(~paid.unsqueeze(2),0.)
        def pool(z):
            return torch.cat([context,z.sum(1),z.square().sum(1),paid.sum(1,keepdim=True)],1)
        blank=vals*0
        blank[:,:,:9]=extra[:,:,:9]*paid.unsqueeze(2)
        b=self.sethead(pool(blank))
        a=self.sethead(pool(vals))
        active=paid.any(1)
        u=raw.squeeze(-1).masked_fill(~paid,0).sum(1)
        s=u+(a[:,0]-b[:,0])*active
        t=(F.logsigmoid(a[:,1])-F.logsigmoid(b[:,1]))*active
        return base,s,t,a,b,post,u
def support(tags):
    return np.concatenate([np.concatenate([np.load(R/f'{kind}_{t}.npz')['x'] for t in tags]) for kind in ('support61','nested64')],1)
def draw(mask):
    order=torch.rand_like(mask,dtype=torch.float32).masked_fill(~mask,5).argsort(1).argsort(1)
    return mask&(order<1+(torch.rand((len(mask),1),device='cuda')>.25))
def sample65(tags,norm):
    x,h=test52(tags,scaler59())
    raw=support(tags)
    assert (raw[:,:,1]==-1).all()
    u,ok,_=pack63(raw,norm)
    return x,h,u,ok
@torch.no_grad()
def infer(m,data):
    m.eval()
    out=[]
    for batch in zip(*(a.split(512) for a in data)):
        score,s,t,a,b,post,u=m(batch[0].float(),*batch[1:])
        out.append(torch.stack([score,s,t,u],0))
    return torch.cat(out,1).cpu().numpy()
def fit():
    a,n,h,g=load52(34)
    x,h,sc=pack52(a,n,h,scaler59())
    del a
    raw=support([f'train{j}' for j in range(34)])
    labels=torch.as_tensor(raw[:,:,1],dtype=torch.long,device='cuda')
    r,mask,norm=pack63(raw)
    del raw
    v,k,u,ok=sample65(VALID,norm)
    base=prior61()
    score,bill,paid=simulate64(base,np.load(R/'cold64.npy'),np.zeros(ok.shape),gate=-2.)
    val=v,k,u,ok&torch.as_tensor(paid,device='cuda')
    _,_,y,d,_,_=panel(VALID)
    q,l,e,t=sample65(TRAIN,norm)
    truth=torch.as_tensor(panel(TRAIN)[2],dtype=torch.float32,device='cuda')
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=Set65().cuda()
        info=m.load_state_dict(torch.load(R/f'net64_{seed}.pt',weights_only=True),strict=False)
        assert all(key.startswith('sethead') for key in info.missing_keys)
        opt=torch.optim.AdamW([{'params':[v for name,v in m.named_parameters() if not name.startswith('sethead')],'lr':.00012},{'params':m.sethead.parameters(),'lr':.002}])
        bce=F.binary_cross_entropy_with_logits
        for epoch in range(6):
            m.train()
            for j in torch.randperm(len(x),device='cuda').split(768):
                use=draw(mask[j])
                target=(j%2==0).float()
                clean=((labels[j]<=0)|~use).all(1).float()
                s,g,t0,a,b,p,_=m(x[j].float(),h[j],r[j],use)
                active=use.any(1)
                aux=bce(a[active,1],clean[active])+bce(b[active,1],clean[active])+F.cross_entropy(p[use],labels[j][use])
                loss=bce(s,target)+bce(s+g,target)+aux*.45
                opt.zero_grad();loss.backward();opt.step()
        torch.save(m.state_dict(),R/f'set65_{seed}.pt')
        pred=[infer(m,val)]
        opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.05)
        for epoch in range(9):
            m.train()
            for j in torch.randperm(len(q),device='cuda').split(480):
                use=draw(t[j])
                s,g,*_=m(q[j].float(),l[j],e[j],use)
                loss=bce(s,truth[j])+bce(s+g,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (0,3,8):
                pred.append(infer(m,val))
                torch.save(m.state_dict(),R/f'set65_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev65.npz',out=runs,base=score,paid=paid,bill=bill)
        print(seed,flush=True)
    for z in np.mean(runs,0):
        print([[metric(y,d,score+w*gain)[0] for w in (.5,1.)] for gain in z[1:]])
if __name__=='__main__':fit()

