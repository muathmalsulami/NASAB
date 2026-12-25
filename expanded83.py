from message82 import *
def new_data83(n):
    sc,mu,sigma=scaler59()
    f=np.load(R/'norm73.npz')
    sc.mean_=f['center'];sc.scale_=f['scale'];sc.n_features_in_=197
    f=np.load(R/'norm76.npz')
    center,spread=f['mean'],f['std']
    x=[];h=[];z=[];span=[]
    for j in range(n):
        with np.load(R/f'frame83_{j:03d}.npz') as g:
            a=g['raw'];trees=g['trees'];u=g['style'].astype('f')
            assert np.all((u[:,:,0]==0)==((a[:,:,0]+a[:,:,8])==0))
            b=np.log1p(trees[:,:60].reshape(len(a),10,6))
            cur=np.concatenate([u,b,a[:,:,:8]+a[:,:,8:16],abs(a[:,:,:8]-a[:,:,8:16]),a[:,:,16:]],2)
            z.append(((cur-center)/spread).clip(-5,5))
            gaps=chronology76(g['gap'])
            span.append(np.digitize(gaps,[2,4,9]))
            sample,paths,_=pack52(g['data'],g['size'],evidence(a,trees),(sc,mu,sigma))
            x.append(sample);h.append(paths)
    return torch.cat(x),torch.cat(h),torch.as_tensor(np.concatenate(z),device='cuda'),torch.as_tensor(np.concatenate(span),device='cuda'),(sc,mu,sigma),(center,spread)
def score83():
    active=np.load(R/'cold64.npy')>=-2
    return prior77()+.2*active*np.load(R/'dev79.npz')['scores'][:,-1].mean(0)
def run83(n=34):
    x,h,z,span,sc,norm=new_data83(n)
    print('train',len(x),x.shape,z.shape,flush=True)
    valid=(*view73(VALID,sc),pack76(VALID,norm)[0])
    train=(*view73(TRAIN,sc),pack76(TRAIN,norm)[0])
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    base=score83()
    active=np.load(R/'cold64.npy')>=-2
    ref=np.load(R/'dev76.npz')['scores'][:,1:].mean((0,1))
    bce=F.binary_cross_entropy_with_logits
    runs=[]
    for seed in range(702,706):
        torch.manual_seed(seed)
        m=Temporal76(z.shape[-1]).cuda()
        m.load_state_dict(torch.load(R/f'net76_{seed}_7.pt',weights_only=True))
        opt=torch.optim.AdamW(m.parameters(),lr=.00045)
        pred=[]
        for epoch in range(18):
            if epoch==9:opt=torch.optim.AdamW(m.parameters(),lr=.0004)
            m.train()
            for j in torch.randperm(len(x) if epoch<9 else len(truth),device='cuda').split(768):
                if epoch<9:
                    u=x[j].float()
                    partial=[]
                    handle=m.edit.inner.register_forward_hook(lambda module,args,out:partial.append(out))
                    score,order,duration=m(u,h[j],z[j])
                    handle.remove()
                    label=m.edit.reconstruct(partial[0]).squeeze(-1)
                    hidden=bce(label,u[...,1].clamp(0,1),reduction='none')
                    weak=((hidden*u[...,0]).sum((1,2))/u[...,0].sum((1,2)).clamp(min=1)).mean()
                    aux=F.cross_entropy(duration.flatten(0,1),span[j].flatten())
                    loss=bce(score,(j%2==0).float())+.15*F.cross_entropy(order.flatten(1),j%2)+.55*aux+.3*weak
                else:
                    score,_,_=m(*(a[j].float() for a in train))
                    loss=bce(score,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (8,9,12,17):
                m.eval()
                with torch.no_grad():
                    pred.append(torch.cat([m(*(v.float() for v in b))[0] for b in zip(*(u.split(512) for u in valid))]).cpu().numpy())
                torch.save(m.state_dict(),R/f'net83_{n}_{seed}_{epoch}.pt')
        runs.append(pred)
        np.savez_compressed(R/f'dev83_{n}.npz',scores=runs)
        v=np.mean(runs,0)
        print(seed,[metric(y,d,base+.7*active*(a-ref)) for a in (v[0],v[1:].mean(0))],flush=True)
if __name__=='__main__':run83()
