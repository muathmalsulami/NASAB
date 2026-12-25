from all77 import *
def load78(tags,stats=None):
    z,norm=pack76(tags,None if stats is None else stats[0])
    data=[]
    for t in tags:
        q=np.load(R/f'trajectory78_{t}.npz')['x'].astype('f')
        if not str(t).startswith('train'):
            exp=np.load(R/f'exposure{t}.npz')['data']
            price=np.where(exp[:,:,1]>0,2048+exp[:,:,1]+(1-exp[:,:,0])*(8192+exp[:,:,2:6].sum(2)),0).sum(1)
            g=np.load(R/f'graphs41_{t}.npz')
            missing=(price!=g['spent'])|(g['x'][:,330]!=0)
            q[missing]=0
            assert not missing.any() or t in TRAIN
        data.append(q)
    a=np.concatenate(data)
    mu,sigma=(a.mean((0,1)),a.std((0,1)).clip(.01)) if stats is None else stats[1]
    return torch.cat([z,torch.tensor(((a-mu)/sigma).clip(-5,5),device='cuda')],2),(norm,(mu,sigma))
def reference78():
    m=np.load(R/'cold64.npy')>=-2
    p=prior77()
    return p+.2*m*np.load(R/'dev77.npz')['scores'][:,-1].mean(0)
def fit78():
    x,h,sc=training73()
    z,norm=load78([f'train{i}' for i in range(34)])
    np.savez(R/'norm78.npz',mean=norm[1][0],std=norm[1][1])
    gaps=chronology76(np.load(R/'cadence69.npy'))
    span=torch.as_tensor(np.digitize(gaps,[2,4,9]),device='cuda',dtype=torch.long)
    valid=(*view73(VALID,sc),load78(VALID,norm)[0])
    train=(*view73(TRAIN,sc),load78(TRAIN,norm)[0])
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    base=reference78()
    active=np.load(R/'cold64.npy')>=-2
    ref=np.load(R/'dev76.npz')['scores'][:,1:].mean((0,1))
    bce=F.binary_cross_entropy_with_logits
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=Temporal76(z.shape[-1]).cuda()
        weights=torch.load(R/f'net76_{seed}_7.pt',weights_only=True)
        weights['encoder.0.weight']=F.pad(weights['encoder.0.weight'],(0,47))
        m.load_state_dict(weights)
        opt=torch.optim.AdamW([dict(params=[v for k,v in m.named_parameters() if not k.startswith(('encoder','interval','patch'))],lr=.00004),dict(params=[v for k,v in m.named_parameters() if k.startswith(('encoder','interval','patch'))],lr=.001)])
        pred=[]
        for epoch in range(15):
            if epoch==6:opt=torch.optim.AdamW(m.parameters(),lr=.0004)
            m.train()
            for j in torch.randperm(len(x) if epoch<6 else len(truth),device='cuda').split(768):
                if epoch<6:
                    score,order,duration=m(x[j].float(),h[j],z[j])
                    aux=F.cross_entropy(duration.flatten(0,1),span[j].flatten())
                    loss=bce(score,(j%2==0).float())+.15*F.cross_entropy(order.flatten(1),j%2)+.55*aux
                else:
                    score,_,_=m(*(a[j].float() for a in train))
                    loss=bce(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,6,9,14):
                m.eval()
                with torch.no_grad():
                    pred.append(torch.cat([m(*(v.float() for v in b))[0] for b in zip(*(u.split(512) for u in valid))]).cpu().numpy())
                torch.save(m.state_dict(),R/f'net78_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/'dev78.npz',scores=runs)
        v=np.mean(runs,0)
        print(seed,[metric(y,d,base+.7*active*(a-ref)) for a in (v[0],v[1:].mean(0))],flush=True)
if __name__=='__main__':fit78()
