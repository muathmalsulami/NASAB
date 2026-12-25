from fit78 import *
def tensors82(tags,stats=None):
    raw=support(tags)
    assert np.array_equal(raw[:,:,2],np.concatenate([np.load(R/f'allowed82_{t}.npy') for t in tags]))
    x=np.zeros((len(raw),4,8,69),np.float16)
    edge=np.zeros((len(raw),4,8,16,9),np.uint8)
    start=0
    for t in tags:
        with np.load(R/f'support82_{t}.npz') as f:
            i,j,k=f['ids'].T
            a=f['vec']
            assert a.shape[1]==68
            assert raw[start+i,j,2].all()
            x[start+i,j,k,0]=1
            x[start+i,j,k,1:]=a
            edge[start+i,j,k]=f['edge'].reshape(-1,16,9)
            start+=int(f['n'])
    assert start==len(x)
    if stats is None:
        norm=StandardScaler().fit(x[...,1:][x[...,0]>0])
        r,ok,sm=pack63(raw)
        stats=(norm,sm)
        np.savez(R/'stats82.npz',center=norm.mean_,scale=norm.scale_,support=sm.mean_,spread=sm.scale_)
    else:
        norm,sm=stats
        r,ok,_=pack63(raw,sm)
        assert (raw[:,:,1]==-1).all()
    for i in range(0,len(x),2048):
        a=x[i:i+2048,:,:,1:]
        a[:]=norm.transform(a.reshape(-1,68).astype('f')).reshape(a.shape).clip(-5,5)
    return (torch.as_tensor(x,device='cuda'),torch.as_tensor(edge,device='cuda'),r,ok),stats,torch.as_tensor(raw[:,:,1],device='cuda',dtype=torch.long)
def primary82(tags,training):
    sc=scaler59()
    if training:
        a,n,h,g=load52(34)
        x,_,_=pack52(a,n,h,sc)
    else:x,_=test52(tags,sc)
    return x[:,:,:8].reshape(-1,16,157).contiguous()
def mlp82(a,b):
    return nn.Sequential(nn.Linear(a,48),nn.SiLU(),nn.Dropout(.14),nn.Linear(48,b))
class Messages82(nn.Module):
    def __init__(self):
        super().__init__()
        self.primary=mlp82(155,24)
        self.aux=mlp82(68,24)
        self.links=nn.Linear(9,2)
        self.change=mlp82(24*3+9,24)
        self.trade=mlp82(224,32)
        self.role=mlp82(48+48+32+1,3)
        self.hidden=mlp82(24,1)
        self.delta=mlp82(48+48+32+1+3,1)
    def forward(self,base,x,z,edge,r,paid):
        def pool(u,mask):
            return torch.cat([(u*mask).sum(-2)/mask.sum(-2).clamp(min=1),u.masked_fill(~mask,-5).amax(-2)*mask.any(-2)],-1)
        a=self.primary(x[...,2:])
        b=self.aux(z[...,1:])
        mask=x[...,0:1]>0
        link=torch.log1p(edge.float())
        attn=self.links(link).masked_fill(~mask[:,None,None],-1e4).softmax(-2)
        context=torch.einsum('bfhlk,bld->bfhkd',attn,a).flatten(-2)
        node=self.change(torch.cat([b,context,link.amax(-2)],-1))
        file=pool(node,z[...,0:1]>0)
        primary=pool(a,mask)
        joint=torch.cat([primary[:,None].expand(-1,4,-1),file,self.trade(r),base[:,None,None].expand(-1,4,-1)],-1)
        role=self.role(joint)
        gain=self.delta(torch.cat([joint,role.log_softmax(2)],-1)).squeeze(-1)
        return gain*paid,role,self.hidden(a).squeeze(-1)
def fit82():
    tags=[f'train{j}' for j in range(34)]
    tr,stats,label=tensors82(tags)
    val,_,_=tensors82(VALID,stats)
    x=primary82(tags,True)
    v=primary82(VALID,False)
    assert len(x)==len(label)
    table=np.load(R/'counter70.npz')
    assert table['cap82']
    p,q=[torch.tensor(table[k][:,0],device='cuda') for k in ('train','dev')]
    paid=torch.tensor(np.load(R/'policy70_False_0.npz')['paid'],device='cuda')&val[-1]
    y,d=panel(VALID)[2:4]
    old=np.load(R/'policy70_False_0.npz')['pred']-np.load(R/'dev65.npz')['base']
    base=prior77()+.2*(np.load(R/'cold64.npy')>=-2)*np.load(R/'dev79.npz')['scores'][:,-1].mean(0)
    runs=[]
    for seed in range(4):
        torch.manual_seed(820+seed)
        m=Messages82().cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        out=[]
        for epoch in range(12):
            if epoch==8:opt.param_groups[0]['lr']=.0005
            m.train()
            for j in torch.randperm(len(x),device='cuda').split(768):
                z,e,r,ok=[a[j] for a in tr]
                use=draw(ok)
                u=x[j].float()
                g,role,h=m(p[j],u,z.float(),e,r,use)
                target=(j%2==0).float()
                loss=F.binary_cross_entropy_with_logits(p[j]+g.sum(1),target)
                weak=F.binary_cross_entropy_with_logits(h,u[...,1].clamp(0,1),reduction='none')
                loss=loss+.4*F.cross_entropy(role[ok],label[j][ok])+.25*(weak*u[...,0]).sum()/u[...,0].sum().clamp(min=1)
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,8,11):
                m.eval()
                with torch.no_grad():
                    pieces=[]
                    for s in range(0,len(v),512):
                        j=slice(s,s+512)
                        z,e,r,ok=[a[j] for a in val]
                        g,_,_=m(q[j],v[j].float(),z.float(),e,r,paid[j])
                        pieces.append(g)
                    out.append(torch.cat(pieces).cpu().numpy())
                torch.save(m.state_dict(),R/f'msg82_{seed}_{epoch}.pt')
        runs.append(out)
        np.savez_compressed(R/'dev82.npz',scores=runs)
        gain=np.mean(runs,(0,1)).sum(1)
        print(seed,[metric(y,d,b) for b in (base,base-old+.5*gain,base+.4*gain)],flush=True)
if __name__=='__main__':fit82()
