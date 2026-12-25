from prior89 import *
class Clean90(Evidence88):
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(nn.Linear(55,48),nn.SiLU(),nn.Dropout(.2),nn.Linear(48,3))
        self.before=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,z,m,p,e,paid,meta):
        _,role=super().forward(z,m,p,e,paid,meta)
        return role
def clean90(net,z,m,p,e,paid,meta):
    result=[]
    h=net.read.register_forward_hook(lambda mdl,inp,val:result.append(val) or val[:,:1])
    try:role=net(z,m,p,e,paid,meta)
    finally:h.remove()
    a,b,c=result[0].unbind(1)
    init=net.before(torch.stack([p,p.abs(),m[:,0].sum(1).log1p(),m[:,1].sum(1).log1p()],1)).flatten()
    valid=m.any((1,2))
    change=(F.logsigmoid(a)-F.logsigmoid(init))*valid
    return change,b*valid,c*valid,a,init,role
def run90():
    tags=[f'train{i}' for i in range(34)]
    train,_,stats=data88(tags)
    labels=torch.as_tensor(np.concatenate([np.load(R/f'labels90_{t}.npz')['labels'] for t in tags]),device='cuda',dtype=torch.long)
    assert torch.equal(labels>=0,train[1])
    val,_,_=data88(VALID,stats)
    qz,qm,qe,qok,qmeta=val
    cache=np.load(R/'counter70.npz')
    assert cache['cap82']
    p,q=[torch.tensor(cache[k][:,0],device='cuda') for k in ('train','dev')]
    replay=np.load(R/'replay87_False.npz')
    bought=torch.as_tensor(replay['paid'],device='cuda')&qok
    seen=torch.as_tensor(replay['seen'],device='cuda')
    qm=qm&seen[:,:,None]
    y,d=panel(VALID)[2:4]
    runs=[]
    bce=F.binary_cross_entropy_with_logits
    for seed in range(4):
        torch.manual_seed(seed+900)
        model=Clean90().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        series=[]
        for epoch in range(12):
            if epoch==8:opt.param_groups[0]['lr']=.0005
            model.train()
            for j in torch.randperm(len(p),device='cuda').split(640):
                z,m,e,ok,meta=[a[j] for a in train]
                m[:,1]&=((torch.rand(len(j),device='cuda')<.25)|(meta[:,:2,0].sum(1)<2))[:,None]
                use=draw(ok&m[:,:,:2].reshape(-1,4))
                shift,gain,adjust,full,prior,role=clean90(model,z,m,p[j],e,use,meta)
                target=(j%2==0).float()
                clean=((labels[j]<=0)|~m).all((1,2)).float()
                aux=F.cross_entropy(role[m],labels[j][m])
                visible=m.any((1,2))
                logclean=bce(full[visible],clean[visible])+bce(prior[visible],clean[visible])
                loss=bce(p[j]+gain,target)+bce(p[j]+shift+adjust,target)+.45*(aux+logclean)
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (4,7,11):
                model.eval()
                with torch.no_grad():
                    g=[]
                    for batch in zip(*(v.split(512) for v in (qz,qm,q,qe,bought,qmeta))):
                        shift,gain,adjust,*_=clean90(model,*batch)
                        g.append(torch.stack([shift,gain,shift+adjust]))
                    series.append(torch.cat(g,1).cpu().numpy())
                torch.save(model.state_dict(),R/f'clean90_{seed}_{epoch}.pt')
        runs.append(series)
        np.savez_compressed(R/'dev90.npz',scores=runs)
        baseline=replay['base']+.75*replay['delta']
        print(seed,[[metric(y,d,baseline+w*k)[0] for w in (.2,.5)] for k in np.mean(runs,(0,1))],flush=True)
if __name__=='__main__':run90()

