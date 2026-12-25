from scale52 import *
from torch.optim.swa_utils import AveragedModel,get_ema_multi_avg_fn
def risk(s,tau=.35):
    positive=s[:,0]
    a=positive.detach()
    lo=a.min()-10*tau;hi=a.max()+10*tau
    for _ in range(15):
        threshold=(lo+hi)/2
        p=torch.sigmoid((a-threshold)/tau)
        low=p.mean()>.35
        lo=torch.where(low,threshold,lo)
        hi=torch.where(low,hi,threshold)
    p=torch.sigmoid((a-threshold)/tau)
    w=p*(1-p)
    threshold=threshold+((positive-a)*w).sum()/w.sum().clamp(min=1e-6)
    return torch.sigmoid((s[:,1]-threshold)/tau).mean()
def train53(x,h,v,k,seed,weight,ownerweights,epochs=24):
    torch.manual_seed(seed)
    m=PathHunks(x.shape[-1]-2,h.shape[-1]).cuda()
    avg=AveragedModel(m,multi_avg_fn=get_ema_multi_avg_fn(.985))
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.04)
    out=[]
    for epoch in range(epochs):
        m.train()
        for j in torch.randperm(len(x)//2,device='cuda').split(512):
            idx=(j[:,None]*2+torch.arange(2,device='cuda')).flatten()
            u=x[idx].float()
            score,logits,labels=m(u,h[idx])
            s=score.view(-1,2)
            main=F.binary_cross_entropy_with_logits(score,(idx%2==0).float(),reduction='none')
            order=F.cross_entropy(logits.flatten(1),idx%2,reduction='none')
            rank=F.softplus(s[:,1]-s[:,0])
            valid=u[...,0]
            patches=F.binary_cross_entropy_with_logits(labels,u[...,1].clamp(0,1),reduction='none')
            aux=(patches*valid).sum((1,2))/valid.sum((1,2)).clamp(min=1)
            loss=((main+.25*order+.45*aux)*ownerweights[idx]).mean()+.1*rank.mean()
            if epoch>=5 and weight:loss=loss+weight*risk(s)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            avg.update_parameters(m)
        if epoch in (10,17):opt.param_groups[0]['lr']*=.4
        if epoch in (7,13,19,epochs-1):
            avg.eval()
            with torch.inference_mode():out.append(torch.cat([avg(v[i:i+512].float(),k[i:i+512])[0] for i in range(0,len(v),512)]).cpu().numpy())
    torch.save(avg.module.state_dict(),R/f'net53_{seed}.pt')
    return out
if __name__=='__main__':
    a,n,h,g=load52(34)
    x,h,sc=pack52(a,n,h)
    v,k=test52(VALID,sc)
    del a
    _,ix,size=np.unique(g,return_inverse=True,return_counts=True)
    _,_,y,d,_,_=panel(VALID)
    base=np.load(R/'profile50_4.npz')['scores'][-1]
    runs=[]
    for i,(strength,exponent) in enumerate(((0.,0.),(1.,0.),(.5,.3),(1.5,.15))):
        w=(size[ix].astype(float)+5)**(-exponent)
        weights=torch.as_tensor(w/w.mean(),device='cuda',dtype=torch.float32)
        runs.append(train53(x,h,v,k,903+i,strength,weights))
        s=np.mean(runs[-1],0)
        print(i,[metric(y,d,base+t*s) for t in (.2,.4,.6)],metric(y,d,s),flush=True)
        np.savez_compressed(R/'dev53.npz',scores=runs)
