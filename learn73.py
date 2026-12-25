from set65 import *
def training73():
    a,n,h,g=load52(34)
    z=np.concatenate([np.load(R/f'recur73_train{i}.npz')['x'] for i in range(34)])
    sc=StandardScaler().fit(z)
    old,mu,sigma=scaler59()
    sc.mean_=np.r_[old.mean_,sc.mean_]
    sc.scale_=np.r_[old.scale_,sc.scale_]
    sc.n_features_in_=197
    np.savez(R/'norm73.npz',center=sc.mean_,scale=sc.scale_)
    return pack52(np.c_[a,z],n,h,(sc,mu,sigma))
def view73(tags,sc):
    n,h=map(np.concatenate,zip(*(read49(t) for t in tags)))
    z=np.concatenate([np.load(R/f'recur73_{t}.npz')['x'] for t in tags])
    assert (h[:,1]==-1).all()
    return pack52(np.c_[h,z],n,view48(tags),sc)[:2]
def run():
    x,h,sc=training73()
    v,k=view73(VALID,sc)
    t,r=view73(TRAIN,sc)
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    base=np.load(R/'policy70_False_0.npz')['pred']
    active=np.load(R/'cold64.npy')>=-2
    ref=np.load(R/'dev59.npz')['scores'][0].mean((0,1))
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=PathHunks(197,203).cuda()
        w=torch.load(R/f'net52_{seed}_12.pt',weights_only=True)
        w['edit.inp.0.weight']=F.pad(w['edit.inp.0.weight'],(0,42))
        m.load_state_dict(w)
        opt=torch.optim.AdamW([dict(params=[v for n,v in m.named_parameters() if not n.startswith('edit.inp')],lr=.00016),dict(params=m.edit.inp.parameters(),lr=.0012)])
        pred=[]
        bce=F.binary_cross_entropy_with_logits
        for epoch in range(18):
            if epoch==9:opt=torch.optim.AdamW(m.parameters(),lr=.0004)
            m.train()
            for j in torch.randperm(len(x) if epoch<9 else len(t),device='cuda').split(768):
                if epoch<9:
                    u=x[j].float()
                    score,logits,l=m(u,h[j])
                    target=(j%2==0).float()
                    weak=bce(l,u[...,1].clamp(0,1),reduction='none')
                    loss=bce(score,target)+.35*((weak*u[...,0]).sum((1,2))/u[...,0].sum((1,2)).clamp(min=1)).mean()+.15*F.cross_entropy(logits.flatten(1),j%2)
                else:
                    score,_,_=m(t[j].float(),r[j])
                    loss=bce(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (8,9,12,17):
                m.eval()
                with torch.no_grad():
                    pred.append(torch.cat([m(a.float(),b)[0] for a,b in zip(v.split(512),k.split(512))]).cpu().numpy())
                torch.save(m.state_dict(),R/f'net73_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev73.npz',scores=runs)
        z=np.mean(runs,0)
        print(seed,[metric(y,d,base+active*.7*(s-ref)) for s in (z[0],z[1:].mean(0))],flush=True)
if __name__=='__main__':run()
