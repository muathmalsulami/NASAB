from scale52 import *
from paired40 import groups40
from rate53 import risk
def scaler59():
    f=np.load(R/'scale52.npz')
    sc=StandardScaler()
    sc.mean_=f['center'];sc.scale_=f['scale']
    return sc,f['mu'],f['sigma']
def train59(x,h,g,truth,v,k,seed,beta):
    torch.manual_seed(seed)
    m=PathHunks(x.shape[-1]-2,h.shape[-1]).cuda()
    m.load_state_dict(torch.load(R/f'net52_{seed}_12.pt',weights_only=True))
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.05)
    out=[]
    for epoch in range(12):
        m.train()
        for j in torch.randperm(len(g),device='cuda').split(256):
            idx=g[j].flatten()
            s,_,_=m(x[idx].float(),h[idx])
            y=truth[idx]
            main=F.binary_cross_entropy_with_logits(s,y)
            t=s.reshape(-1,4)
            mask=y.reshape(-1,4)[:,0]>0
            paired=F.softplus(t[mask,1:]-t[mask,:1]).mean()
            loss=main+.12*paired
            if beta and mask.sum()>10:
                pos=t[mask,0]
                neg=t[mask,1:]
                pair=torch.stack([pos.repeat_interleave(3),neg.flatten()],1)
                loss=loss+beta*risk(pair)
            opt.zero_grad();loss.backward();opt.step()
        if epoch==6:opt.param_groups[0]['lr']=.0001
        if epoch in (0,3,7,11):
            m.eval()
            with torch.inference_mode():
                out.append(torch.cat([m(v[i:i+512].float(),k[i:i+512])[0] for i in range(0,len(v),512)]).cpu().numpy())
    return out
if __name__=='__main__':
    sc=scaler59()
    x,h=test52(TRAIN,sc)
    v,k=test52(VALID,sc)
    _,_,truth,d,_,_=panel(TRAIN)
    g,_=groups40(TRAIN)
    assert (d[g]==np.arange(1,5)).all()
    g=torch.as_tensor(g,device='cuda')
    truth=torch.as_tensor(truth,dtype=torch.float32,device='cuda')
    _,_,y,d,_,_=panel(VALID)
    base=np.load(R/'profile50_4.npz')['scores'][-1]
    runs=[]
    for beta in (0.,1.5):
        series=[train59(x,h,g,truth,v,k,j,beta) for j in range(702,706)]
        runs.append(series)
        for s in np.mean(series,0):
            print(beta,metric(y,d,s),[metric(y,d,base+z*s) for z in (.2,.4,.7)],flush=True)
        np.savez_compressed(R/'dev59.npz',scores=runs)
